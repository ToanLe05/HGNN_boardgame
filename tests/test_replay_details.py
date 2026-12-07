"""Replay metadata regressions across native and suite entry points."""
import gzip
import importlib
import json
import math
import tempfile
import unittest
from uuid import uuid4
from unittest.mock import patch
from pathlib import Path

import torch

from Experiments.adapters import Adapter
from Experiments.learning import SACAdapter, play
from Go.replay_rl import ReplayBuffer
from Go.rules import Board
from Go.session import create_session
from Go.config import TrainingConfig
from Go.self_play import play_game
from hgnn_boardgame.replay_details import _DEFINITIONS, position_control


class ReplayDetailsTests(unittest.TestCase):
    def test_every_native_game_has_a_valid_board_metric(self):
        for game in _DEFINITIONS:
            with self.subTest(game=game):
                board = importlib.import_module(f'{game}.rules').Board()
                native = importlib.import_module(f'{game}.replay_rl').ReplayBuffer()
                self.assertEqual(native.details.game, game)
                before = board.snapshot()
                for _ in range(5):
                    first, second = position_control(game, board)
                    self.assertEqual(first['agent']['total'], second['opponent']['total'])
                    self.assertEqual(first['agent']['ally_occupied'], second['opponent']['enemy_occupied'])
                    for pair in (first, second):
                        for counts in pair.values():
                            self.assertEqual(counts['total'], counts['empty'] +
                                             counts['ally_occupied'] + counts['enemy_occupied'])
                    self.assertEqual(before, board.snapshot())
                    moves = list(board.legal_moves)
                    if not moves:
                        break
                    board.push(moves[0])
                    before = board.snapshot()

    def test_go_partitions_territory_and_capturable_enemy_by_perspective(self):
        board = Board(3, 0, setup=[(0, -1), (1, 1), (5, 1), (8, 1)])
        white, black = position_control('Go', board)
        self.assertEqual(black['agent']['ally_occupied'], 3)
        self.assertEqual(black['agent']['enemy_occupied'], 1)
        self.assertEqual(white['opponent']['ally_occupied'], 1)
        self.assertEqual(white['opponent']['enemy_occupied'], 3)

    def test_native_real_rollout_and_legacy_gzip_round_trip(self):
        torch.set_num_threads(2)
        board = Board(3, .5, moves=['pass'])
        session = create_session(TrainingConfig(hidden_dim=8, board_size=3, komi=.5))
        # Choose pass using the real policy, so the decisive one-ply replay is deterministic.
        with patch('Go.policy.forward', return_value=(torch.arange(10.), None)):
            result = play_game(session.agent, session.agent, board=board,
                               max_plies=1, temperature=0, seed=42)
        self.assertTrue(result['finished'])
        buffer = ReplayBuffer(expected_settings=(3, .5))
        buffer.add_episode(result['rows'])
        row = buffer.rows[0]
        self.assertEqual(row['behavior_probability'], 1.)
        self.assertEqual(row['behavior_seed'], 42)
        self.assertEqual(row['agent_side'], 'player_2')
        self.assertEqual(row['ply'], 1)
        self.assertGreaterEqual(row['decision_seconds'], 0.)
        self.assertEqual(row['game_timing']['move_decision_seconds'], [row['decision_seconds']])
        self.assertEqual(row['game_timing']['mean_decision_seconds'], row['decision_seconds'])
        self.assertEqual(row['control']['game']['positions'], 2)
        self.assertEqual(row['control']['game']['sums']['agent']['total'],
                         row['control']['obs']['agent']['total'] + row['control']['end']['agent']['total'])

        path = Path(tempfile.gettempdir()) / f'test-replay-details-{uuid4().hex}.gz'
        self.addCleanup(path.unlink, missing_ok=True)
        buffer.save(path)
        restored = ReplayBuffer(expected_settings=(3, .5))
        restored.load(path)
        self.assertEqual(list(buffer.rows), list(restored.rows))
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            keys = ('obs', 'action', 'done', 'reward', 'terminal', 'next', 'perspective')
            json.dump([{key: row[key] for key in keys}], stream)
        restored.load(path)
        migrated = restored.rows[0]
        self.assertEqual(migrated['control']['obs'], row['control']['obs'])
        self.assertIsNone(migrated['behavior_probability'])
        self.assertIsNone(migrated['behavior_seed'])
        self.assertIsNone(migrated['decision_seconds'])
        self.assertIsNone(migrated['game_timing'])
        self.assertNotIn('game', migrated['control'])

    def test_suite_random_collection_has_behavior_and_control(self):
        adapter = Adapter('Hex', {'size': 3})
        game = play(adapter, None, None, max_plies=9, temperature=1., seed=73)
        self.assertTrue(game['finished'])
        durations = game['move_decision_seconds']
        self.assertEqual(len(durations), len(game['moves']))
        self.assertAlmostEqual(game['mean_decision_seconds'], math.fsum(durations) / len(durations))
        buffer = SACAdapter(adapter, 64).create_buffer(1)
        for rows in game['rows'].values():
            buffer.add_episode(rows)
        self.assertEqual(len(buffer), len(game['moves']))
        for row in buffer.rows:
            choices = adapter.legal_names(adapter.restore(row['obs']))
            self.assertEqual(row['behavior_probability'], 1 / len(choices))
            self.assertEqual(row['behavior_seed'], 73)
            self.assertEqual(row['decision_seconds'], durations[row['ply'] - row['game_start_ply']])
            if row['done']:
                self.assertEqual(row['control']['game']['positions'], 1 + len(game['moves']))
                self.assertEqual(row['game_timing']['move_decision_seconds'], durations)
                self.assertEqual(row['game_timing']['mean_decision_seconds'], game['mean_decision_seconds'])
            else:
                self.assertIsNone(row['game_timing'])
        path = Path(tempfile.gettempdir()) / f'test-replay-details-{uuid4().hex}.gz'
        self.addCleanup(path.unlink, missing_ok=True)
        buffer.save(path)
        restored = SACAdapter(adapter, 64).create_buffer(1)
        restored.load(path)
        self.assertEqual(list(buffer.rows), list(restored.rows))

    def test_invalid_game_mean_does_not_replace_existing_replay(self):
        adapter = Adapter('Othello', {'size': 4})
        game = play(adapter, None, None, max_plies=32, temperature=1., seed=73)
        self.assertTrue(game['finished'])
        buffer = SACAdapter(adapter, 64).create_buffer(1)
        buffer.add_episode(game['rows'][True])
        original = list(buffer.rows)
        path = Path(tempfile.gettempdir()) / f'test-replay-timing-{uuid4().hex}.gz'
        self.addCleanup(path.unlink, missing_ok=True)
        broken = dict(original[-1], game_timing=dict(original[-1]['game_timing'], mean_decision_seconds=99.))
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump([broken], stream)
        with self.assertRaisesRegex(ValueError, 'Mean decision time'):
            buffer.load(path)
        self.assertEqual(list(buffer.rows), original)


if __name__ == '__main__':
    unittest.main()
