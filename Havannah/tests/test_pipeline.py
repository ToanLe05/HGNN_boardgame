import unittest,os,tempfile,json
from pathlib import Path
import torch
from Havannah.rules import Board,restore
from Havannah.session import create_session
from Havannah.config import TrainingConfig
from Havannah.environment import HavannahEnvironment
from Havannah.actions import encode_candidates
from Havannah.real_data import load_rows
from Havannah.self_play import play_game
from Havannah.replay_rl import DiscreteSAC,ReplayBuffer
from Havannah.supervised import validate_splits
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_geometry(self):
  for n in (3,4,8,10):
   b=Board(size=n);self.assertEqual(len(b.points),3*n*(n-1)+1);self.assertEqual(sum(bool(x) for x in b.corner_masks),6)
   for k in range(6):self.assertEqual(sum(bool(x&(1<<k)) for x in b.edge_masks),n-2)
 def test_ring_all_center_occupancies(self):
  b=Board(size=4);i=b.cells.index((0,0));p=[0]*len(b.points)
  for j in b.neighbors[i]:p[j]=1
  for center in (0,1,2):
   p[i]=center;t=Board(size=4,points=p,swap_available=False);self.assertEqual(t.outcome().termination,'ring')
  p[b.neighbors[i][0]]=0;self.assertIsNone(Board(size=4,points=p,swap_available=False).outcome())
 def test_triangle_not_ring(self):
  b=Board(size=4);p=[0]*len(b.points)
  for pos in [(0,0),(1,0),(0,1)]:p[b.cells.index(pos)]=1
  self.assertIsNone(Board(size=4,points=p).outcome())
 def test_bridge(self):
  b=Board(size=4);p=[0]*len(b.points)
  for q in range(4):p[b.cells.index((q,3-q))]=1
  self.assertEqual(Board(size=4,points=p).outcome().termination,'bridge')
 def test_fork(self):
  b=Board(size=4);p=[0]*len(b.points)
  for pos in [(0,0),(1,0),(2,-1),(3,-1),(0,1),(-1,2),(-1,3),(-1,0),(-1,-1),(-1,-2)]:p[b.cells.index(pos)]=1
  self.assertEqual(Board(size=4,points=p).outcome().termination,'fork')
 def test_swap_history(self):
  b=Board(size=4);m=b.names[5];b.push(m);self.assertIn('swap',b.legal_moves);b.push('swap');self.assertEqual(b.points[5],2);self.assertTrue(b.turn);self.assertEqual(restore(b.snapshot()).position_key(),b.position_key())
 def test_network(self):
  b=Board(size=4);o=HavannahEnvironment(b).observe();self.assertEqual(o['state'].shape,(271,15));s=create_session(TrainingConfig(hidden_dim=8));p,v=s.agent(o['state'],o['H'],o['candidates']);(-p.log_softmax(0)[0]+v.square().sum()).backward()
  rev=encode_candidates(b,o['moves'][::-1]);torch.testing.assert_close(rev['features'],o['candidates']['features'].flip(0))
 def test_corpus(self):
  rows=list(load_rows(Path(__file__).resolve().parents[2]/'Data/Havannah/segments.jsonl'));self.assertEqual(len(rows),824);validate_splits(rows)
  for r in rows:self.assertIn(r['target'],restore(r['observation']).legal_moves);self.assertIsNone(r['value'])
 def test_replay_resume(self):
  s=create_session(TrainingConfig(hidden_dim=8));g=play_game(s.agent,s.agent,board=Board(size=3),max_plies=20);self.assertTrue(g['finished']);l=DiscreteSAC(s);l.buffer.add_episode(g['rows']);l.update(2);l.updates=32;l.update(2)
  with tempfile.TemporaryDirectory(dir=os.environ.get('HAVANNAH_TEST_TMP')) as f:
   p=Path(f);l.save(p/'sac.pt');l.buffer.save(p/'replay.gz');other=DiscreteSAC.from_checkpoint(p/'sac.pt');other.buffer.load(p/'replay.gz');self.assertEqual(other.updates,33)
  self.assertEqual(play_game(s.agent,s.agent,max_plies=1)['rows'],[])
if __name__=='__main__':unittest.main()
