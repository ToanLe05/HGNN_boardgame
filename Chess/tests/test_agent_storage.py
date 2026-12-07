import copy
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
import chess
import torch
from Chess.config import TrainingConfig
from Chess.session import create_session
from Chess.checkpoints import save_checkpoint, session_from_checkpoint, atomic_torch_save
from Chess.replay_rl import DiscreteSAC
from Chess.environment import ChessEnvironment
from Chess.control import controlled_squares, game_control, accumulate_control, SIDES, FIELDS, DEFINITION


class StorageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.path = Path(__file__).resolve().parents[1] / ('.storage-test-'+uuid.uuid4().hex+'.pt')

    def tearDown(self):
        self.path.unlink(missing_ok=True)
        self.path.with_suffix('.pt.tmp').unlink(missing_ok=True)

    def test_control_unique_attacks_and_occupancy_for_both_colors(self):
        board = chess.Board('7k/8/8/8/3p4/2P1P3/8/K7 w - - 0 1')
        counts = controlled_squares(board, chess.WHITE)
        self.assertEqual(counts['agent'], dict(total=6, ally_occupied=0, enemy_occupied=1, empty=5))
        self.assertEqual(counts['opponent'], dict(total=5, ally_occupied=2, enemy_occupied=0, empty=3))
        black = controlled_squares(board, chess.BLACK)
        self.assertEqual(black['agent']['enemy_occupied'], 2)
        board = chess.Board('7k/8/8/8/8/8/1P6/K7 w - - 0 1')
        self.assertEqual(controlled_squares(board, chess.WHITE)['agent'],
                         dict(total=5, ally_occupied=1, enemy_occupied=0, empty=4))

    def test_game_and_position_averages_are_distinct(self):
        stats = {}
        for positions, value, color in [(2, 1., 'white'), (4, 3., 'black')]:
            measured = dict(definition=DEFINITION, positions=positions,
                sums={s: {k: positions*value for k in FIELDS} for s in SIDES},
                means={s: {k: value for k in FIELDS} for s in SIDES})
            accumulate_control(stats, measured, color)
        self.assertEqual(stats['mean_per_game']['agent']['total'], 2.)
        self.assertAlmostEqual(stats['mean_per_position']['agent']['total'], 14/6)
        self.assertEqual(stats['colors'], {'white': 1, 'black': 1})

    def test_complete_architecture_weights_outputs_optimizer_and_statistics_roundtrip(self):
        session = create_session(TrainingConfig(hidden_dim=12, hgnn_depth=4,
            num_evolved_hyperedges=5, policy_hidden_dims=(24, 16), value_hidden_dims=(9,),
            dnn_activation='gelu'))
        session.agent.hgnn1.use_evolved_topology = True
        obs = ChessEnvironment().observe()
        args = obs['state'], obs['H'], obs['candidates']
        logits, value = session.agent(*args)
        (logits.sum()+value.sum()).backward()
        session.optimizer.step()
        board = chess.Board()
        moves = ['f2f3', 'e7e5', 'g2g4', 'd8h4']
        for move in moves: board.push_uci(move)
        measured = game_control(dict(opening='', moves=moves, color='white', final_fen=board.fen()))
        self.assertEqual(measured['positions'], 5)
        accumulate_control(session.control_statistics, measured, 'white')
        save_checkpoint(session, self.path)
        restored = session_from_checkpoint(self.path)
        self.assertEqual(session.config.network_config(), restored.config.network_config())
        self.assertEqual(session.control_statistics, restored.control_statistics)
        self.assertTrue(restored.agent.hgnn1.use_evolved_topology)
        for name, weights in session.agent.state_dict().items():
            self.assertTrue(torch.equal(weights, restored.agent.state_dict()[name]), name)
        for a,b in zip(session.agent(*args), restored.agent(*args)):
            self.assertTrue(torch.equal(a,b))
        for key, state in session.optimizer.state_dict()['state'].items():
            for name, value in state.items():
                self.assertTrue(torch.equal(value, restored.optimizer.state_dict()['state'][key][name]))
        sac = DiscreteSAC(session)
        sac.save(self.path)
        loaded = DiscreteSAC.from_checkpoint(self.path)
        self.assertEqual(loaded.session.control_statistics, session.control_statistics)
        for name in ('actor', 'reference', 'q1', 'q2', 't1', 't2'):
            for key, value in getattr(sac,name).state_dict().items():
                self.assertTrue(torch.equal(value, getattr(loaded,name).state_dict()[key]))

    def test_failed_save_keeps_previous_checkpoint(self):
        self.path.write_bytes(b'previous checkpoint')
        def fail(payload, path):
            Path(path).write_bytes(b'partial')
            raise OSError('simulated disk failure')
        with patch('torch.save', side_effect=fail), self.assertRaises(OSError):
            atomic_torch_save({}, self.path)
        self.assertEqual(self.path.read_bytes(), b'previous checkpoint')
        self.assertFalse(self.path.with_suffix('.pt.tmp').exists())


if __name__ == '__main__': unittest.main()
