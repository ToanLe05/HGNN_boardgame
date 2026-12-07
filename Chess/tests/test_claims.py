"""The temporary global draw-claim lock applies at every boundary."""
import unittest
from unittest.mock import patch
import chess
import torch
from Chess.actions import CLAIM_DRAW, legal_candidates, encode_candidates
from Chess.environment import ChessEnvironment
from Chess.policy import claim_policy_mask, select_hgnn_move
from Chess.session import create_session
from Chess.config import TrainingConfig
from Chess.rl_experiment import choose, OpponentPool
from Chess.replay_rl import snapshot


class ClaimTests(unittest.TestCase):
    def test_global_lock_at_environment_candidate_and_policy_boundaries(self):
        torch.set_num_threads(2)
        session = create_session(TrainingConfig(hidden_dim=8))
        board = chess.Board('7k/8/8/8/8/8/q7/K7 w - - 100 1')
        self.assertTrue(board.can_claim_draw())
        self.assertNotIn(CLAIM_DRAW, legal_candidates(board))
        with self.assertRaisesRegex(ValueError, 'disabled'):
            encode_candidates(board, [CLAIM_DRAW])
        env = ChessEnvironment(board)
        with self.assertRaisesRegex(ValueError, 'disabled'): env.step(CLAIM_DRAW)
        with self.assertRaisesRegex(ValueError, 'disabled'): env.claim_draw()
        self.assertIsNone(env.outcome())
        candidates = {'features': torch.zeros(2, 13)}
        candidates['features'][1, 12] = 1
        for training in (True, False):
            mask = claim_policy_mask(torch.tensor([0., 100.]), torch.tensor([-.9]),
                                     candidates, session.config, training=training)
            self.assertEqual(mask.tolist(), [True, False])
            action, _ = choose(session.agent, board, session.config, None, training=training)
            self.assertNotEqual(action, CLAIM_DRAW)
            decision = select_hgnn_move(session, board,
                        [{'chess_move': m} for m in board.legal_moves], training=training)
            self.assertNotEqual(decision['move']['chess_move'], CLAIM_DRAW)

    def test_engine_never_claims_in_eval_or_train(self):
        from unittest.mock import Mock
        board = chess.Board('7k/8/8/8/8/8/q7/K7 w - - 100 1')
        pool = OpponentPool.__new__(OpponentPool)
        pool.engine = Mock()
        pool.engine.play.return_value.move = next(iter(board.legal_moves))
        for training in (False, True):
            action, _ = pool.move(board, None, 'stockfish_strong', training=training)
            self.assertNotEqual(action, CLAIM_DRAW)
        pool.engine.analyse.assert_not_called()

if __name__ == '__main__': unittest.main()
