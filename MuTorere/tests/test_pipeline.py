import copy,json,os,tempfile,unittest,random
from pathlib import Path
from unittest.mock import patch
import torch
from MuTorere.rules import Board,restore
from MuTorere.topology import NEIGHBORS,EDGES
from MuTorere.actions import encode_candidates,move_to_action,action_to_move
from MuTorere.environment import MuTorereEnvironment
from MuTorere.session import create_session
from MuTorere.config import TrainingConfig
from MuTorere.engine import SearchTeacher
from MuTorere.solve import ExactTeacher,tablebase
from MuTorere.self_play import play_game
from MuTorere.replay_rl import ReplayBuffer,DiscreteSAC
from MuTorere.checkpoints import save_checkpoint,load_checkpoint
from MuTorere.supervised import prepare,train

def winning():return Board((1,2,0,1,1,1,2,2,2))
def rows():
    boards,edges,values,distances=tablebase();teacher=ExactTeacher();out=[]
    for key,b in boards.items():
        if values[key]==1 and distances[key]==1:
            out.append(dict(game_id=f'synthetic-{len(out)}',observation=b.snapshot(),**teacher.label(b),source='Generated retrograde fixture, NOT downloaded puzzle or human record'))
            if len(out)==6:return out

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_failed_download_is_recorded_not_fabricated(self):
        from MuTorere.fetch_data import fetch
        with tempfile.TemporaryDirectory(dir=os.environ.get('MU_TORERE_TEST_TMP')) as folder:
            with patch('MuTorere.fetch_data.urlopen',side_effect=ValueError('blocked')):result=fetch(folder)
            self.assertEqual(result['raw_bytes'],0);self.assertEqual(result['files'],0)
            self.assertEqual(result['status'],'puzzle_source_found_download_blocked')
            manifest=json.loads((Path(folder)/'manifest.json').read_text(encoding='utf-8'));self.assertIn('blocked',manifest['download_attempts'][0]['error'])
    def test_downloaded_strategy_rows_keep_source_groups(self):
        from MuTorere.real_data import load_puzzle_rows
        folder=Path(__file__).resolve().parents[2]/'Data/MuTorere'
        rows=list(load_puzzle_rows(folder));self.assertEqual(len(rows),5)
        self.assertEqual(len({r['game_id'] for r in rows}),2)
        for row in rows:
            b=restore(row['observation']);self.assertIn(row['target'],b.legal_moves)
            _,_,values,_=tablebase();self.assertEqual(values[b.position_key()],-values[b.successor(row['target']).position_key()])
            self.assertIsNone(row['value'])
    def test_geometry_and_centre_restriction(self):
        b=Board();self.assertEqual(len(EDGES),16);self.assertEqual(b.legal_moves,('3:0','8:0'))
        self.assertNotIn('1:0',b.legal_moves);self.assertNotIn('2:0',b.legal_moves)
        # Restriction survives later turns; it's not the FirstMove ruleset.
        later=Board(moves=['3:0','4:3','0:4','3:0','2:3','0:2'])
        self.assertIsNone(later.outcome())
        for m in later.legal_moves:self.assertEqual(action_to_move(move_to_action(m)),m)
    def test_no_captures_and_terminal(self):
        b=winning();a=b.successor('3:2');self.assertTrue(a.outcome().winner);self.assertEqual(a.points.count(1),4)
        self.assertEqual(a.points.count(2),4);self.assertEqual(a.legal_moves,())
        self.assertEqual(restore(a.snapshot()).points,a.points)
        with self.assertRaises(ValueError):a.push('6:3')
        with self.assertRaises(ValueError):Board([0]*9)
    def test_tablebase_bellman_all_states(self):
        boards,edges,values,distances=tablebase();self.assertEqual(len(boards),1260)
        for key,b in boards.items():
            if not edges[key]:self.assertEqual(values[key],-1);continue
            self.assertEqual(values[key],max(-values[ch] for _,ch in edges[key]))
            label=ExactTeacher().label(b);child=b.successor(label['target']).position_key()
            self.assertEqual(label['value'],-values[child])
            if values[key]==1:self.assertEqual(distances[key],1+min(distances[ch] for _,ch in edges[key] if values[ch]==-1))
            if values[key]==-1:self.assertEqual(distances[key],1+max(distances[ch] for _,ch in edges[key]))
    def test_loop_history_is_not_automatic_draw(self):
        b=Board();teacher=ExactTeacher()
        for _ in range(100):b.push(teacher.label(b)['target'])
        self.assertIsNone(b.outcome());self.assertGreater(max(b.counts.values()),3)
        self.assertEqual(restore(b.snapshot()).counts,b.counts)
    def test_same_player_transitions(self):
        rng=random.Random(1729);b=Board();sequence=[]
        for _ in range(500):
            if b.outcome() is not None:break
            move=rng.choice(b.legal_moves);sequence.append(move);b.push(move)
        self.assertIsNotNone(b.outcome())
        s=create_session(TrainingConfig(hidden_dim=8))
        with patch('MuTorere.self_play.select_hgnn_move',side_effect=sequence):game=play_game(s.agent,s.agent,max_plies=500)
        ReplayBuffer().add_episode(game['rows'])
        for r in game['rows']:
            if not r['done']:self.assertEqual(restore(r['obs']).turn,restore(r['next']).turn)
    def test_network_features_gradient_and_permutation(self):
        b=Board();obs=MuTorereEnvironment(b).observe();self.assertEqual(obs['state'].shape,(9,14));self.assertEqual(obs['H'].shape,(9,17))
        rev=encode_candidates(b,obs['moves'][::-1]);torch.testing.assert_close(rev['features'],obs['candidates']['features'].flip(0))
        s=create_session(TrainingConfig(hidden_dim=8));p,v=s.agent(obs['state'],obs['H'],obs['candidates'])
        (-p.log_softmax(0)[0]+v.square().sum()).backward();self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)
    def test_teacher_budget_and_supervised_checkpoint(self):
        self.assertEqual(SearchTeacher(depth=1).label(winning())['value'],1)
        self.assertIsNone(SearchTeacher(depth=1).label(Board())['value'])
        with self.assertRaises(RuntimeError):SearchTeacher(depth=2,max_nodes=1).label(Board())
        with tempfile.TemporaryDirectory(dir=os.environ.get('MU_TORERE_TEST_TMP')) as folder:
            f=Path(folder);(f/'rows.json').write_text(json.dumps(rows()));prepare(f/'rows.json',f/'dataset.json')
            s,r=train(f/'dataset.json',f/'model',epochs=2,config=TrainingConfig(hidden_dim=8));self.assertEqual(len(r['history']),2)
            save_checkpoint(s,f/'actor.pt');other=create_session();load_checkpoint(other,f/'actor.pt')
            for a,b in zip(s.agent.parameters(),other.agent.parameters()):torch.testing.assert_close(a,b)
            payload=torch.load(f/'actor.pt',weights_only=True);payload['metadata']['game']='chess';torch.save(payload,f/'bad.pt')
            old=other.agent
            with self.assertRaises(ValueError):load_checkpoint(other,f/'bad.pt')
            self.assertIs(other.agent,old)
    def test_complete_game_sac_and_resume_truncation(self):
        s=create_session(TrainingConfig(hidden_dim=8))
        with patch('MuTorere.self_play.select_hgnn_move',return_value='3:2'):
            game=play_game(s.agent,s.agent,board=winning(),max_plies=1)
        learner=DiscreteSAC(s);learner.buffer.add_episode(game['rows']);self.assertEqual(learner.target(game['rows'][0]).item(),1)
        old=copy.deepcopy(learner.q1.state_dict());learner.update(1)
        self.assertTrue(any(not torch.equal(v,learner.q1.state_dict()[k]) for k,v in old.items()))
        learner.updates=32;old=copy.deepcopy(s.agent.state_dict());learner.update(1)
        self.assertTrue(any(not torch.equal(v,s.agent.state_dict()[k]) for k,v in old.items()))
        with tempfile.TemporaryDirectory(dir=os.environ.get('MU_TORERE_TEST_TMP')) as folder:
            f=Path(folder);learner.save(f/'sac.pt');loaded=DiscreteSAC.from_checkpoint(f/'sac.pt');self.assertEqual(loaded.updates,33)
            learner.buffer.save(f/'replay.gz');loaded.buffer.load(f/'replay.gz');self.assertEqual(len(loaded.buffer),1)
        cut=play_game(s.agent,s.agent,max_plies=1);self.assertTrue(cut['truncated']);self.assertEqual(cut['rows'],[])
    def test_esp_and_report(self):
        from MuTorere.population import ModuleESP,PopulationEvaluator
        from MuTorere.report_pipeline import run
        def finish(*args,**kwargs):
            with patch('MuTorere.self_play.select_hgnn_move',return_value='3:2'):return play_game(*args,board=winning(),max_plies=1)
        with tempfile.TemporaryDirectory(dir=os.environ.get('MU_TORERE_TEST_TMP')) as folder:
            f=Path(folder);(f/'rows.json').write_text(json.dumps(rows()));prepare(f/'rows.json',f/'dataset.json')
            cfg=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6)
            esp=ModuleESP(create_session(cfg));evaluator=PopulationEvaluator(cfg,f/'dataset.json',max_plies=1)
            with patch('MuTorere.population.play_game',side_effect=finish):p=esp.generation_step(evaluator,f/'population.pt')
            self.assertEqual(len(p['games']),12);self.assertEqual(ModuleESP.load(f/'population.pt').generation,1)
            with patch('MuTorere.report_pipeline.play_game',side_effect=finish):r=run(f/'dataset.json',f/'report',epochs=1,games=1,max_plies=1)
            self.assertEqual(r['completed_training_games'],1)
            with patch('MuTorere.population.play_game',return_value=dict(finished=False)):
                with self.assertRaises(RuntimeError):esp.generation_step(evaluator,f/'bad.pt')
            self.assertFalse((f/'bad.pt').exists())
if __name__=='__main__':unittest.main()
