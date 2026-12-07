import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from Toono.rules import Board,restore,move_name,endpoints
from Toono.topology import N,INITIAL,ADJACENT,JUMPS,DISTANCE,PATHS
from Toono.fixtures import capture_fixture,tactical_fixtures
from Toono.environment import ToonoEnvironment
from Toono.actions import encode_candidates,move_to_action,action_to_move
from Toono.config import TrainingConfig
from Toono.session import create_session
from Toono.checkpoints import save_checkpoint,load_checkpoint
from Toono.self_play import play_game
from Toono.replay_rl import DiscreteSAC
from Toono.engine import SearchTeacher
from Toono.supervised import train,validate_splits
from Toono.real_data import load_rows
from Toono.records import read_trial
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'Data/Toono'

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def temp(self):return tempfile.TemporaryDirectory(dir=os.environ.get('TOONO_TEST_TMP'))
 def test_setup_and_jump_graph(self):
  b=Board();self.assertEqual(N,17);self.assertEqual(b.counts,(6,6));self.assertEqual(len(b.legal_moves),24)
  seen={0};queue=[0]
  while queue:
   for j in JUMPS[queue.pop()]:
    if j not in seen:seen.add(j);queue.append(j)
  self.assertEqual(len(seen),17)
  for a in range(N):
   for b in JUMPS[a]:self.assertEqual(DISTANCE[a][b],3);self.assertTrue(PATHS[a,b])
 def test_exact_distance_differs_from_three_step_walk(self):
  # 0-2-1-8 is a non-backtracking walk of3, but shortest(0,8)=1.
  self.assertIn(2,ADJACENT[0]);self.assertIn(1,ADJACENT[2]);self.assertIn(8,ADJACENT[1]);self.assertEqual(DISTANCE[0][8],1)
  points=[0]*N;points[0]=1;points[9]=2;b=Board(points)
  self.assertNotIn(move_name(0,8),b.legal_moves);self.assertIn(move_name(0,9),b.legal_moves)
 def test_capture_and_terminal_both_players(self):
  for player in (1,2):
   b,m=capture_fixture(player);a=b.successor(m);self.assertEqual(a.counts,(1,0) if player==1 else (0,1));self.assertEqual(a.outcome().winner,player==1);self.assertFalse(a.legal_moves)
 def test_intermediate_occupancy_does_not_block(self):
  name,b,m=next(x for x in tactical_fixtures() if x[0]=='occupied_intermediates');a=b.successor(m)
  self.assertEqual(a.points[2],1);self.assertEqual(a.points[1],2);self.assertEqual(a.points[9],1);self.assertEqual(b.resolve(m)[1],(9,))
 def test_friendly_landing_illegal_and_endpoint_deduplication(self):
  points=[0]*N;points[0]=points[9]=1;points[3]=2;b=Board(points)
  self.assertNotIn(move_name(0,9),b.legal_moves)
  b=Board();self.assertEqual(len(b.legal_moves),len(set(b.legal_moves)))
 def test_snapshots_copy_invalid_and_action_ids(self):
  b=Board();c=b.successor(b.legal_moves[0]);self.assertEqual(b.points,INITIAL);self.assertEqual(restore(c.snapshot()).points,c.points)
  for m in b.legal_moves:self.assertEqual(action_to_move(move_to_action(m)),m)
  with self.assertRaises(ValueError):b.push(move_name(0,1))
  with self.assertRaises(ValueError):Board([0]*17)
  with self.assertRaises(ValueError):Board([1]*7+[2]+[0]*9)
  with self.assertRaises(ValueError):restore(dict(c.snapshot(),representation='chess'))
 def test_tensors_permutation_backward(self):
  b=Board();o=ToonoEnvironment(b).observe();self.assertEqual(o['state'].shape,(17,19));self.assertEqual(o['H'].shape,(17,46))
  rev=encode_candidates(b,list(reversed(o['moves'])));torch.testing.assert_close(rev['features'],o['candidates']['features'].flip(0))
  s=create_session(TrainingConfig(hidden_dim=8));p,v=s.agent(o['state'],o['H'],o['candidates']);(-p.log_softmax(0)[0]+v.square().sum()).backward();self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)
 def test_downloaded_complete_trials_and_corruption(self):
  lengths=[]
  for file in sorted(DATA.glob('RandomTrial_*.txt')):
   moves,meta=read_trial(file.read_text(encoding='utf-8'));lengths.append(len(moves));self.assertTrue(meta['value_known']);self.assertEqual(meta['source_endtype'],'NaturalEnd')
  self.assertEqual(lengths,[75,68])
  bad=(DATA/'RandomTrial_0.txt').read_text(encoding='utf-8').replace('[Remove:type=Vertex,to=8]','[Remove:type=Vertex,to=7]',1)
  with self.assertRaises(ValueError):read_trial(bad)
 def test_data_splits_value_perspective_and_history(self):
  rows=list(load_rows(DATA/'segments.jsonl'));self.assertEqual(len(rows),24);validate_splits(rows)
  self.assertEqual({r['split'] for r in rows},{'train','validation'});self.assertTrue(all(r['value'] in (-1,1) for r in rows))
  for row in rows:
   b=restore(row['observation']);winner=row['source_metadata']['winner'];self.assertEqual(row['value'],1 if winner==b.turn else -1);self.assertIn(row['target'],b.legal_moves)
 def test_supervised_checkpoint_and_optional_test(self):
  with self.temp() as folder:
   p=Path(folder);s,r=train(DATA/'rows.jsonl',p,epochs=1,config=TrainingConfig(hidden_dim=8));self.assertIsNone(r['test']);save_checkpoint(s,p/'a.pt');other=create_session();load_checkpoint(other,p/'a.pt')
   for a,b in zip(s.agent.parameters(),other.agent.parameters()):torch.testing.assert_close(a,b)
   d=torch.load(p/'a.pt',weights_only=True);d['metadata']['topology_sha256']='wrong';torch.save(d,p/'bad.pt');old=other.agent
   with self.assertRaises(ValueError):load_checkpoint(other,p/'bad.pt')
   self.assertIs(old,other.agent)
 def test_common_data_trainer(self):
  from Data.train import train as shared_train
  with self.temp() as folder:
   _,r=shared_train('Toono',DATA/'segments.jsonl',folder,epochs=1,hidden_dim=8,max_per_kind=1);self.assertIsNone(r['test']);self.assertEqual(r['validation']['positions'],1)
 def test_teacher_budget_and_proven_terminal(self):
  b,m=capture_fixture();label=SearchTeacher(depth=1).label(b);self.assertEqual(label['target'],m);self.assertEqual(label['value'],1)
  self.assertIsNone(SearchTeacher(depth=1).label(Board())['value'])
  with self.assertRaises(RuntimeError):SearchTeacher(depth=2,max_nodes=1).label(Board())
 def test_sac_actor_updates_and_full_resume(self):
  b,m=capture_fixture();s=create_session(TrainingConfig(hidden_dim=8,sac_critic_warmup=0,sac_min_actor_updates=2))
  with patch('Toono.self_play.select_hgnn_move',return_value=m):game=play_game(s.agent,s.agent,board=b,max_plies=1)
  learner=DiscreteSAC(s);learner.record_collection(game);learner.buffer.add_episode(game['rows']);learner.train_updates(2,batch_size=1);self.assertGreaterEqual(learner.actor_updates,2)
  with self.temp() as folder:
   p=Path(folder);learner.save(p/'sac.pt');learner.buffer.save(p/'replay.gz');other=DiscreteSAC.from_checkpoint(p/'sac.pt');other.buffer.load(p/'replay.gz');self.assertEqual(other.actor_updates,learner.actor_updates)
 def test_truncation_never_draw_and_esp_rejection(self):
  from Toono.population import ModuleESP,PopulationEvaluator
  cfg=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6);s=create_session(cfg)
  g=play_game(s.agent,s.agent,max_plies=1);self.assertTrue(g['truncated']);self.assertFalse(g['rows']);self.assertIsNone(g['result'])
  with self.temp() as folder:
   path=Path(folder)/'population.pt'
   with self.assertRaisesRegex(RuntimeError,'Truncated fitness'):ModuleESP(s).generation_step(PopulationEvaluator(cfg,DATA/'rows.jsonl',max_plies=1),path)
   self.assertFalse(path.exists())
 def test_stochastic_esp_balanced_complete_generation_and_resume(self):
  from Toono.population import ModuleESP,PopulationEvaluator
  torch.manual_seed(1729)
  cfg=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6)
  evaluator=PopulationEvaluator(cfg,DATA/'rows.jsonl',max_plies=800,temperature=1.,seed=1729)
  with self.temp() as folder:
   path=Path(folder)/'p.pt';result=ModuleESP(create_session(cfg)).generation_step(evaluator,path);self.assertEqual(len(result['games']),12)
   self.assertTrue(all(r['white_games']==r['black_games']==3 for r in result['records']));restored=ModuleESP.load(path);self.assertEqual(restored.generation,1)
   bad=torch.load(path,weights_only=True);bad['protocol']['checkpoint_metadata']['game']='chess';torch.save(bad,path)
   with self.assertRaises(ValueError):ModuleESP.load(path)
if __name__=='__main__':unittest.main()
