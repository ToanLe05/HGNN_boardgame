"""Regression checks independent of Stockfish and a running JVM."""
import ast
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import uuid

import chess
import torch

from Chess.actions import ACTION_SIZE, move_to_action, action_to_move
from Chess.checkpoints import save_checkpoint, load_checkpoint
from Chess.config import TrainingConfig
from Chess.encoding import board_to_tensor
from Chess.hypergraphs import create_chess_hyperedges
from Chess.ludii_moves import ludii_to_uci, get_valid_ludii_moves
from hgnn_boardgame.models import GeneralBoardAgent
from Chess.policy import select_hgnn_move
from Chess.session import create_session
from hgnn_boardgame.training import train_after_game
from Chess.simulation import play_one_game

ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.session = create_session(TrainingConfig(hidden_dim=16))

    def test_candidate_permutation_and_node_embeddings(self):
        from Chess.actions import encode_candidates
        from Chess.encoding import STATE_FEATURE_DIM
        board = chess.Board()
        state = board_to_tensor(board)
        self.assertEqual(state.shape, (64, STATE_FEATURE_DIM))
        moves = list(board.legal_moves)
        H = create_chess_hyperedges(board)
        a, _ = self.session.agent(state, H, encode_candidates(board, moves))
        b, _ = self.session.agent(state, H, encode_candidates(board, moves[::-1]))
        self.assertEqual(a.shape, (len(moves),))
        self.assertTrue(torch.allclose(a, b.flip(0), atol=1e-6))
        self.assertGreater(a.std().item(), 0)
        nodes = self.session.agent.encode(state, H)
        self.assertEqual(nodes.shape, (64, 16))
        self.assertFalse(torch.equal(nodes[chess.A1], nodes[chess.H1]))

    def test_every_valid_action_roundtrips(self):
        for action in range(ACTION_SIZE):
            try:
                move = action_to_move(action)
            except ValueError:
                self.assertGreaterEqual(action, 4096)  # off-board promotion slots
                continue
            self.assertEqual(move_to_action(move), action)
        for invalid in (-1, ACTION_SIZE):
            with self.assertRaises(ValueError):
                action_to_move(invalid)

    def test_underpromotion_selection_and_ludii_mapping(self):
        board = chess.Board('7k/P7/8/8/8/8/8/7K w - - 0 1')
        class JavaList:
            def size(self): return 1
            def get(self, index): return '[Move: from=48 to=56]'
        class Moves:
            def moves(self): return JavaList()
        class Game:
            def moves(self, context): return Moves()
        valid = get_valid_ludii_moves(Game(), None, board)
        self.assertEqual({item['uci'] for item in valid}, {'a7a8q', 'a7a8r', 'a7a8b', 'a7a8n'})
        self.assertEqual(ludii_to_uci('[Move: from=48 to=56]', board), 'a7a8q')
        for i, item in enumerate(valid):
            action = move_to_action(item['chess_move'])
            logits = torch.zeros(len(valid))
            logits[i] = 10
            with patch.object(self.session.agent, 'forward', return_value=(logits, torch.zeros(1))):
                decision = select_hgnn_move(self.session, board, valid, temperature=0)
            self.assertEqual(decision['action'], action)
            self.assertEqual(decision['move']['uci'], item['uci'])
            self.assertEqual(len(set(decision['legal_actions'])), 4)

    def test_training_updates_weights(self):
        board = chess.Board()
        board.push_uci("e2e4")
        valid = [{"chess_move": move} for move in board.legal_moves]
        decision = select_hgnn_move(self.session, board, valid, temperature=1, training=True)
        before = self.session.agent.policy_head[0].weight.detach().clone()
        topology = self.session.agent.hgnn1.incidence.clone()
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = train_after_game(self.session, [decision], 1.0)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertFalse(torch.equal(before, self.session.agent.policy_head[0].weight))
        self.assertTrue(torch.equal(topology, self.session.agent.hgnn1.incidence))
        self.assertIsNotNone(self.session.agent.hgnn1.linear.weight.grad)
        self.assertFalse(self.session.agent.training)

    def test_checkpoint_roundtrip_and_reject_old_action_size(self):
        path = ROOT / f'.test-checkpoint-{uuid.uuid4().hex}.pt'
        try:
            self.test_training_updates_weights()
            self.session.completed_games = 7
            self.session.config.claim_min_probability = .9
            with contextlib.redirect_stdout(io.StringIO()):
                save_checkpoint(self.session, path)
                restored = create_session(TrainingConfig(hidden_dim=16))
                load_checkpoint(restored, path)
            self.assertEqual(restored.completed_games, 7)
            self.assertEqual(restored.config.claim_min_probability, .9)
            for key, value in self.session.agent.state_dict().items():
                self.assertTrue(torch.equal(value, restored.agent.state_dict()[key]))
            for key, state in self.session.optimizer.state_dict()['state'].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(value, restored.optimizer.state_dict()['state'][key][name]))
            old = torch.load(path, weights_only=True)
            old.pop('architecture_version')
            torch.save(old, path)
            with self.assertRaisesRegex(ValueError, 'architecture version 3'):
                load_checkpoint(restored, path)
        finally:
            path.unlink(missing_ok=True)

    def test_notebook_code_is_valid_python(self):
        notebook = json.loads((ROOT / 'hgnn-test.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))

    def test_simulation_connects_modules_without_training_incomplete_game(self):
        class Context:
            def __init__(self, game, trial): self.board = chess.Board()
            def trial(self): return self
            def state(self): return self
            def over(self): return self.board.is_game_over(claim_draw=False)
            def mover(self): return 1 if self.board.turn else 2

        class Game:
            def start(self, context): pass
            def apply(self, context, move): context.board.push(move)

        def mapped_moves(game, context, board):
            return [dict(chess_move=move, ludii_move=move, uci=move.uci(),
                         is_promotion=False) for move in board.legal_moves]

        teacher = SimpleNamespace(
            configure=lambda options: None,
            analyse=lambda board, limit, multipv, root_moves: [
                {'pv': [root_moves[0]], 'score': chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)}],
            quit=lambda: None,
        )
        runtime = SimpleNamespace(game=Game(), Context=Context, Trial=lambda game: None)
        before = {key: value.clone() for key, value in self.session.agent.state_dict().items()}
        with patch('Chess.simulation.get_valid_ludii_moves', mapped_moves), \
             patch('chess.engine.SimpleEngine.popen_uci', return_value=teacher), \
             patch('Chess.simulation.save_checkpoint') as save:
            stats = play_one_game(self.session, runtime, train=False, verbose=False, max_plies=2)
        self.assertEqual(stats['result'], 'INCOMPLETE')
        self.assertIsNone(stats['error'])
        self.assertEqual(stats['num_plies'], 2)
        self.assertEqual(stats['num_hgnn_moves'], 1)
        self.assertIsNone(stats['metrics'])
        self.assertEqual(self.session.completed_games, 0)
        save.assert_not_called()
        for key, value in self.session.agent.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


if __name__ == '__main__':
    unittest.main()
