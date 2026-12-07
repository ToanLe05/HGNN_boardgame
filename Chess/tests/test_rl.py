import copy
import json
from pathlib import Path
import time
import uuid
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import chess
import torch
from Chess.config import TrainingConfig
from Chess.session import create_session
from Chess.replay_rl import DiscreteSAC,ReplayBuffer,snapshot,restore
from Chess.rl_experiment import play, run


class RLTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        self.prefix = ".rl-test-" + uuid.uuid4().hex
        self.paths = []
        self.config=TrainingConfig(hidden_dim=8,max_plies=1,
            length_config_path=str(self.path("config.json")))
        self.session=create_session(self.config)
    def path(self, name):
        path=Path(__file__).resolve().parents[1] / (self.prefix+"-"+name)
        self.paths.extend([path, Path(str(path)+".tmp")])
        return path
    def tearDown(self):
        for path in self.paths: path.unlink(missing_ok=True)

    def test_length_record_is_monotone_and_persisted(self):
        self.config.record_game_length(145)
        self.assertEqual(self.config.max_plies,145)
        self.config.record_game_length(40)
        restored=TrainingConfig(max_plies=2,length_config_path=self.config.length_config_path)
        self.assertEqual(restored.max_plies,145)
        self.assertEqual(restored.longest_game_plies,145)
        self.assertFalse(json.loads(Path(self.config.length_config_path).read_text(encoding='utf-8'))['training_ply_cutoff'])

    def test_continuation_requires_replay_and_unused_test(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            run(episodes=0)
        with self.assertRaisesRegex(ValueError, 'requires replay'):
            run(resume='previous.pt')
        from Chess.rl_experiment import TEST_OPENINGS
        path = self.path('openings.json')
        path.write_text(json.dumps(TEST_OPENINGS), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'already used'):
            run(resume='previous.pt', warm_replay='replay.gz', test_openings_path=path)

    def test_full_game_both_colors_and_terminal_sign(self):
        for color in (chess.WHITE,chess.BLACK):
            def scripted(board):
                return ['f2f3','e7e5','g2g4','d8h4'][len(board.move_stack)]
            pool=SimpleNamespace(config=self.config,new_game=lambda:None,
                potential=lambda board,color:.2,
                move=lambda board,rng,opponent,**kwargs:(scripted(board),'stockfish_strong'))
            clock = iter([1., 1.125, 2., 2.25, 3., 3.5, 4., 5.])
            fake_time = SimpleNamespace(perf_counter=lambda: next(clock), monotonic=time.monotonic)
            with patch('Chess.rl_experiment.time', fake_time), patch(
                    'Chess.rl_experiment.choose',
                    side_effect=lambda agent,board,config,generator,**kwargs:(scripted(board),.5)):
                game,rows=play(self.session.agent,pool,'',color,1,training=True)
            self.assertEqual(game['plies'],4)  # max_plies=1 must not cut a training game
            self.assertEqual(game['reward'],-1 if color else 1)
            self.assertTrue(rows[-1]['done'])
            self.assertIsNone(rows[-1]['next'])
            self.assertAlmostEqual(rows[-1]['reward'],game['reward']-.2)
            self.assertTrue(all(restore(r['obs']).turn==color for r in rows))
            self.assertEqual(game['move_decision_seconds'], [.125, .25, .5, 1.])
            self.assertEqual(game['mean_decision_seconds'], .46875)
            self.assertEqual([row['decision_seconds'] for row in rows],
                             [.125, .5] if color else [.25, 1.])
            self.assertEqual(rows[-1]['game_timing']['move_decision_seconds'], game['move_decision_seconds'])
            self.assertEqual(rows[-1]['game_timing']['mean_decision_seconds'], game['mean_decision_seconds'])

    def test_replay_history_capacity_and_roundtrip(self):
        board=chess.Board()
        for u in ['g1f3','g8f6','f3g1','f6g8']*2: board.push_uci(u)
        obs=snapshot(board)
        self.assertTrue(restore(obs).can_claim_threefold_repetition())
        row=dict(obs=obs,action='e2e4',reward=1.,next=None,done=True,behavior_probability=.0001)
        buffer=ReplayBuffer(capacity=2)
        for _ in range(3): buffer.add_episode([row])
        self.assertEqual(len(buffer),2)
        with self.assertRaises(ValueError): buffer.add_episode([dict(row,done=False)])
        path=self.path('replay.gz');buffer.save(path)
        restored=ReplayBuffer(capacity=2);restored.load(path, require_no_claims=False)
        self.assertEqual(list(buffer.rows),list(restored.rows))
        restored.load(path, require_no_claims=True)
        self.assertEqual(len(restored), 0)
        buffer.rows.clear()
        buffer.add_episode([dict(row, training_claims_allowed=False)])
        buffer.save(path)
        restored.load(path, require_no_claims=True)
        self.assertEqual(len(restored), 1)

    def test_sac_expected_target_and_terminal_mask(self):
        sac=DiscreteSAC(self.session)
        row={'reward':.4,'done':True,'next':None}
        self.assertAlmostEqual(sac.target(row).item(),.4)
        row.update(done=False,next=snapshot(chess.Board()))
        p=torch.tensor([.25,.75]);logp=p.log()
        with patch('Chess.replay_rl.distribution',return_value=(p,logp,None,None)), \
             patch('Chess.replay_rl.forward',side_effect=[(torch.tensor([1.,3.]),None),(torch.tensor([2.,2.]),None)]):
            target=sac.target(row)
        expected=.4+.99*(p*(torch.tensor([1.,2.])-.02*logp)).sum().item()
        self.assertAlmostEqual(target.item(),expected,places=5)
        self.assertFalse(target.requires_grad)

    def test_legacy_reinforce_rejects_stale_data(self):
        from hgnn_boardgame.training import train_after_game
        with self.assertRaisesRegex(ValueError, "Stale"):
            train_after_game(self.session, [{"policy_version": -1}], 1.)

    def test_old_replay_updates_and_resume(self):
        sac=DiscreteSAC(self.session)
        self.assertFalse(torch.equal(sac.q1.policy_head[0].weight,sac.q2.policy_head[0].weight))
        row=dict(obs=snapshot(chess.Board()),action='e2e4',reward=1.,next=None,done=True,
                 behavior_probability=.0001)
        sac.buffer.add_episode([row]);sac.updates=32
        before=copy.deepcopy(sac.q1.state_dict())
        for _ in range(3):
            metrics=sac.update(1)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertFalse(torch.equal(before['policy_head.2.weight'],sac.q1.state_dict()['policy_head.2.weight']))
        self.assertTrue(all(p.grad is None for p in sac.t1.parameters()))
        self.session.completed_games = 7
        self.session.config.claim_min_probability = .9
        path=self.path('sac.pt');sac.save(path)
        restored=DiscreteSAC(create_session(self.config));restored.load(path)
        self.assertEqual(restored.updates,sac.updates)
        self.assertEqual(restored.session.completed_games,7)
        self.assertEqual(restored.session.config.claim_min_probability,.9)
        for a,b in zip(restored.actor.parameters(),sac.actor.parameters()): self.assertTrue(torch.equal(a,b))


if __name__=='__main__': unittest.main()
