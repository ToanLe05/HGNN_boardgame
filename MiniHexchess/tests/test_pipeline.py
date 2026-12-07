import unittest,json,os,tempfile,copy,random
from pathlib import Path
import torch
from MiniHexchess.rules import Board,restore,NAMES,INDEX,endpoints
from MiniHexchess.session import create_session
from MiniHexchess.config import TrainingConfig
from MiniHexchess.environment import MiniHexchessEnvironment
from MiniHexchess.actions import encode_candidates
from MiniHexchess.checkpoints import save_checkpoint,load_checkpoint
from MiniHexchess.self_play import play_game
from MiniHexchess.replay_rl import DiscreteSAC
from MiniHexchess.real_data import load_rows
from MiniHexchess.supervised import validate_splits,train
from MiniHexchess.engine import SearchTeacher
ROOT=Path(__file__).resolve().parents[2]
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_setup_and_opening(self):
  b=Board();self.assertEqual(len(NAMES),37);self.assertEqual(len(b.pieces),18);self.assertEqual(sum(x.isupper() for x in b.pieces.values()),9)
  self.assertEqual(set(b.legal_moves),{'a2d3','a2d4','a2b5','a2c5','c1d2','c2d3','a3b4','b3c4','c3d4'})
  self.assertNotIn('Q',b.pieces.values())
  self.assertEqual(b.successor('c3d4').fen.split()[4],'0')
 def test_promotion_is_one_turn(self):
  b=Board('6k/3P3/7/7/7/7/K6 w - - 0 1')
  self.assertEqual({m for m in b.legal_moves if len(m)==5},{'d6e7r','d6e7b','d6e7n'})
  for p in 'rbn':
   a=b.successor('d6e7'+p);self.assertFalse(a.turn);self.assertEqual(a.pieces[INDEX['e7']],p.upper());self.assertEqual(len(a.moves),1)
 def test_snapshot_and_illegal(self):
  b=Board(moves=['c3d4']);b.push(b.legal_moves[0]);self.assertEqual(restore(b.snapshot()).fen,b.fen)
  with self.assertRaises(ValueError):b.push('a1g7')
  with self.assertRaises(ValueError):Board('7/7/7/7/7/7/K6 w - - 0 1')
 def test_draw_counter_protocol(self):
  b=Board('6k/7/7/7/7/7/KR5 w - - 99 1');a=b.successor('a1a2');self.assertIsNone(a.outcome().winner);self.assertFalse(a.legal_moves)
 def test_tensors_backward_and_permutation(self):
  b=Board();o=MiniHexchessEnvironment(b).observe();self.assertEqual(o['state'].shape,(37,18));s=create_session(TrainingConfig(hidden_dim=8));p,v=s.agent(o['state'],o['H'],o['candidates']);(-p.log_softmax(0)[0]+v.square().sum()).backward();self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)
  rev=encode_candidates(b,o['moves'][::-1]);torch.testing.assert_close(rev['features'],o['candidates']['features'].flip(0))
 def test_downloaded_rows(self):
  rows=list(load_rows(ROOT/'Data/MiniHexchess/segments.jsonl'));self.assertEqual(len(rows),184);validate_splits(rows)
  for r in rows:self.assertIn(r['target'],restore(r['observation']).legal_moves);self.assertEqual(r['sequence_length'],8)
 def test_supervised_checkpoint(self):
  with tempfile.TemporaryDirectory(dir=os.environ.get('MINI_HEXCHESS_TEST_TMP')) as f:
   p=Path(f);s,r=train(ROOT/'Data/MiniHexchess/rows.jsonl',p/'run',epochs=1,config=TrainingConfig(hidden_dim=8));save_checkpoint(s,p/'a.pt');other=create_session();load_checkpoint(other,p/'a.pt')
   for a,b in zip(s.agent.parameters(),other.agent.parameters()):torch.testing.assert_close(a,b)
   d=torch.load(p/'a.pt',weights_only=True);d['metadata']['game']='chess';torch.save(d,p/'bad.pt');old=other.agent
   with self.assertRaises(ValueError):load_checkpoint(other,p/'bad.pt')
   self.assertIs(old,other.agent)
 def test_incremental_fen_equals_full_engine_replay(self):
  from MiniHexchess.rules import sf,VARIANT,START
  rng=random.Random(51);b=Board()
  for _ in range(80):
   if b.outcome():break
   b.push(rng.choice(b.legal_moves));self.assertEqual(b.fen,sf.get_fen(VARIANT,START,list(b.moves)))
 def test_teacher_budget(self):
  self.assertIn(SearchTeacher(depth=1).label(Board())['target'],Board().legal_moves)
  with self.assertRaises(RuntimeError):SearchTeacher(depth=2,max_nodes=1).label(Board())
 def test_sac_atomic_promotion_resume(self):
  # Near-counter fixture guarantees a genuine terminal draw after one move.
  b=Board('6k/7/7/7/7/7/KR5 w - - 99 1');s=create_session(TrainingConfig(hidden_dim=8));g=play_game(s.agent,s.agent,board=b,max_plies=1);self.assertTrue(g['finished']);l=DiscreteSAC(s);l.buffer.add_episode(g['rows']);l.update(1);l.updates=32;l.update(1)
  with tempfile.TemporaryDirectory(dir=os.environ.get('MINI_HEXCHESS_TEST_TMP')) as f:
   p=Path(f);l.save(p/'sac.pt');l.buffer.save(p/'replay.gz');other=DiscreteSAC.from_checkpoint(p/'sac.pt');other.buffer.load(p/'replay.gz');self.assertEqual(other.updates,33)
  self.assertTrue(play_game(s.agent,s.agent,max_plies=1)['truncated'])
if __name__=='__main__':unittest.main()
