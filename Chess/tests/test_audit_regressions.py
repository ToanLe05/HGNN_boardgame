"""Regressions found by the November 2026 whole-project audit."""
import contextlib
import io
import unittest
from dataclasses import asdict
from unittest.mock import patch

import chess
import torch

from Chess.config import PROJECT_ROOT, TrainingConfig
from Chess.session import create_session
from Chess.policy import select_hgnn_move
from hgnn_boardgame.training import train_after_game
from hgnn_boardgame.evolution import evolve_topology
from Chess.replay_rl import ReplayBuffer, snapshot
from Chess.report_pipeline import ReportExperiment, write_json
import Chess.report_pipeline as pipeline
import test_population
from test_report_pipeline import test_folder as audit_folder


class AuditRegressionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        self.config = TrainingConfig(hidden_dim=8, subpopulation_size=2,
            collaboration_trials=2, evolution_top_k=2, fitness_self_play_games=6)

    def test_worker_preserves_enabled_topology_and_predictions(self):
        session = create_session(self.config)
        session.agent.hgnn1.use_evolved_topology = True
        board = chess.Board()
        from Chess.replay_rl import forward
        expected = forward(session.agent, snapshot(board))
        pipeline._init_worker([session.agent.state_dict()], session.agent.network_config,
                              asdict(self.config), [True])
        worker = pipeline._WORKER_AGENTS[0]
        self.assertTrue(worker.hgnn1.use_evolved_topology)
        actual = forward(worker, snapshot(board))
        for a, b in zip(expected, actual):
            self.assertTrue(torch.equal(a, b))

    def test_topology_change_invalidates_pending_on_policy_data(self):
        session = create_session(self.config)
        board = chess.Board()
        decision = select_hgnn_move(session, board,
            [{'chess_move': m} for m in board.legal_moves], training=True)
        version = session.policy_version
        evolve_topology(session, lambda agent: agent.hgnn1.incidence.sum().item(),
                        population_size=2, mutation_rate=1.)
        self.assertGreater(session.policy_version, version)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            train_after_game(session, [decision], 1.)

    def test_on_policy_update_uses_collection_temperature(self):
        session = create_session(self.config)
        board = chess.Board()
        decision = select_hgnn_move(session, board,
            [{'chess_move': m} for m in board.legal_moves], temperature=.2, training=True)
        with torch.no_grad():
            logits, _ = session.agent(decision['state'], decision['H'], decision['candidates'])
            logp = torch.log_softmax(logits / .2, dim=0)
            entropy = -(logp.exp() * logp).sum().item()
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = train_after_game(session, [decision], 1.)
        self.assertAlmostEqual(metrics['entropy'], entropy, places=6)

    def test_training_rejects_greedy_or_invalid_temperature(self):
        session = create_session(self.config)
        board = chess.Board()
        valid = [{'chess_move': m} for m in board.legal_moves]
        for temperature in (0., -1., float('nan'), float('inf')):
            with self.subTest(temperature=temperature):
                with self.assertRaisesRegex(ValueError, '[Tt]emperature'):
                    select_hgnn_move(session, board, valid, temperature, training=True)

    def test_replay_save_creates_parent_and_preserves_previous_file_on_failure(self):
        with audit_folder() as folder:
            nested = folder / 'nested'
            path = nested / 'replay.json.gz'
            try:
                buffer = ReplayBuffer()
                buffer.save(path)
                before = path.read_bytes()
                with patch('Chess.replay_rl.json.dump', side_effect=OSError('disk failed')):
                    with self.assertRaises(OSError):
                        buffer.save(path)
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse(path.with_suffix('.gz.tmp').exists())
            finally:
                if nested.exists():
                    for file in nested.iterdir():
                        file.unlink()
                    nested.rmdir()

    def test_resume_cannot_shorten_frozen_protocol_or_reopen_tested_run(self):
        with audit_folder() as folder:
            config_path = folder / 'config.json'
            write_json(config_path, dict(hidden_dim=8, subpopulation_size=2,
                collaboration_trials=2, evolution_top_k=2, fitness_self_play_games=6))
            experiment = ReportExperiment(config_path, folder, cycles=3, workers=1)
            with patch('Chess.population.play', side_effect=test_population.PopulationTests.fake_game):
                experiment.search.generation_step(experiment.evaluator, folder / 'population.pt')
            write_json(folder / 'cycles.json', [dict(cycle=1)])
            with self.assertRaisesRegex(ValueError, '[Pp]rotocol'):
                ReportExperiment.resume(folder, cycles=1)
            write_json(folder / 'final_test.json', {})
            with self.assertRaisesRegex(ValueError, '[Tt]est'):
                ReportExperiment.resume(folder, cycles=4)


if __name__ == '__main__':
    unittest.main()
