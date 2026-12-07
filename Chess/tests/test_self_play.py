import copy
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
import chess
import torch
from Chess.config import TrainingConfig
from Chess.session import create_session
from Chess.replay_rl import DiscreteSAC
from Chess.self_play import FrozenAgentOpponent, train_round
from Chess.environment import ChessEnvironment
from Chess.supervised import puzzle_rows


class SelfPlayTests(unittest.TestCase):
    def test_two_learners_both_colors_update_from_complete_games(self):
        torch.set_num_threads(2)
        path = Path(__file__).resolve().parents[1] / ('.selfplay-test-'+uuid.uuid4().hex+'.json')
        learners = [DiscreteSAC(create_session(TrainingConfig(hidden_dim=8,
                    length_config_path=str(path)))) for _ in range(2)]
        before = [copy.deepcopy(x.actor.state_dict()) for x in learners]
        frozen = FrozenAgentOpponent(learners[0].actor, learners[0].session.config)
        for learner in learners:
            learner.updates = 32
            learner.buffer.rows.append({'obsolete': True})
        def scripted(agent, board, config, generator, **kwargs):
            self.assertTrue(kwargs['training'])
            return ['f2f3', 'e7e5', 'g2g4', 'd8h4'][len(board.move_stack)], 1.
        try:
            with patch('Chess.rl_experiment.choose', side_effect=scripted), \
                 patch('Chess.self_play.choose', side_effect=scripted):
                result = train_round(learners, games_per_agent=2, updates=1)
            self.assertEqual(len(result['games']), 4)
            for i, learner in enumerate(learners):
                games = [x['game'] for x in result['games'] if x['learner'] == i]
                self.assertEqual([x['color'] for x in games], ['white', 'black'])
                self.assertEqual([x['reward'] for x in games], [-1., 1.])
                self.assertTrue(all(x['termination'] == 'CHECKMATE' for x in games))
                self.assertEqual(learner.updates, 32 + learner.session.config.sac_min_actor_updates)
                self.assertEqual(learner.session.completed_games, 2)
                self.assertEqual(learner.session.control_statistics['games'], 2)
                self.assertEqual(learner.session.control_statistics['colors'], {'white': 1, 'black': 1})
                self.assertEqual(learner.session.control_statistics['positions'], 10)
                self.assertTrue(any(not torch.equal(before[i][k], v)
                                    for k,v in learner.actor.state_dict().items()))
                self.assertTrue(all('obsolete' not in r for r in learner.buffer.rows))
            for k,v in frozen.agent.state_dict().items():
                self.assertTrue(torch.equal(before[0][k], v))
        finally:
            path.unlink(missing_ok=True)
            path.with_suffix('.json.tmp').unlink(missing_ok=True)

    def test_puzzle_filter_and_environment_successor(self):
        rows = [dict(kind='puzzle', target='e2e4'),
                dict(kind='synthetic_claim', target='e2e4'),
                dict(kind='synthetic_claim', target='claim_draw')]
        self.assertEqual(puzzle_rows(rows), rows[:1])
        source = chess.Board()
        env = ChessEnvironment(source)
        observation, outcome = env.step(chess.Move.from_uci('e2e4'))
        self.assertIsNone(outcome)
        self.assertEqual(source.fen(), chess.STARTING_FEN)
        self.assertFalse(env.board.turn)
        self.assertEqual(observation['state'].shape[0], 64)
        self.assertEqual(observation['H'].shape, (64, 32))
        self.assertEqual(set(observation['moves']), set(env.board.legal_moves))
        self.assertEqual(len(env.board.move_stack), 1)


if __name__ == '__main__': unittest.main()
