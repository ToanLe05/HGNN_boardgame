import copy,json,os,random,re,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from GameOfY.rules import Board,restore
from GameOfY.topology import geometry
from GameOfY.actions import encode_candidates,move_to_action,action_to_move
from GameOfY.environment import GameOfYEnvironment
from GameOfY.session import create_session
from GameOfY.config import TrainingConfig
from GameOfY.supervised import prepare,train,validate_splits
from GameOfY.self_play import play_game
from GameOfY.replay_rl import ReplayBuffer,DiscreteSAC
from GameOfY.checkpoints import save_checkpoint,load_checkpoint
from GameOfY.engine import SearchTeacher
from GameOfY.records import parse_sgf,boardspace_game
from GameOfY.real_data import documents,load_rows
ROOT=Path(__file__).resolve().parents[2]

def winning():
    # Triangle3: a1--a2--a3 connects both upper sides and the bottom.
    return Board(size=3,points=[1,1,0,0,0,2])
def fixtures():
    rng=random.Random(53);out=[]
    for k in range(10):
        b=Board(size=4)
        for _ in range(2+k%4):
            if b.outcome():break
            b.push(rng.choice(b.legal_moves))
        if not b.outcome():out.append(dict(game_id=f'synthetic-{k}',observation=b.snapshot(),target=b.legal_moves[0],value=None))
    return out

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def temp(self):return tempfile.TemporaryDirectory(dir=os.environ.get('GAME_OF_Y_TEST_TMP'))
    def test_triangle_graph_and_goal_masks(self):
        b=Board(size=11);self.assertEqual(len(b.points),66);self.assertFalse(b.swap)
        for bit in (1,2,4):self.assertEqual(sum(bool(m&bit) for m in b.edge_masks),11)
        self.assertEqual(sum(m.bit_count()==2 for m in b.edge_masks),3)
        for i,ns in enumerate(b.neighbors):
            for j in ns:self.assertIn(i,b.neighbors[j])
        with self.assertRaises(ValueError):Board(size=20)
        from GameOfY.population import fixed_openings
        for moves in fixed_openings(20,size=2):self.assertIsNone(Board(size=2,moves=moves).outcome())
    def test_kadon_graph_matches_downloaded_java(self):
        b=Board(variant='kadon93');self.assertEqual(len(b.points),93);self.assertTrue(b.swap)
        self.assertEqual([i for i,a in enumerate(b.neighbors) if len(a)==5],[46,50,92])
        s=(ROOT/'Data/GameOfY/YConstants.java').read_text(encoding='utf-8').split('static int YNeighbors[][] =')[1].split('// derived')[0]
        actual=[tuple(sorted(map(int,re.findall(r'\d+',r)))) for r in re.findall(r'\{([^{}]+)\}',s)]
        self.assertEqual(tuple(actual),b.neighbors)
        for bit in (1,2,4):self.assertEqual(sum(bool(m&bit) for m in b.edge_masks),9)
        self.assertEqual(sum(bool(m) for m in b.edge_masks),24)
    def test_goal_requires_one_component(self):
        p=[0]*10;p[0]=p[9]=1;b=Board(size=4,points=p)
        self.assertEqual(sum((m for _,m in b.components(1))),9)  # masks3 and6, separate groups
        self.assertIsNone(b.outcome())
        b=winning();b.push('a3');self.assertTrue(b.outcome().winner);self.assertFalse(b.legal_moves)
        with self.assertRaises(ValueError):b.push('b3')
    def test_pie_changes_owner_without_reflection(self):
        b=Board(variant='kadon93',moves=['d9']);i=b.name_to_site['d9'];self.assertIn('swap',b.legal_moves)
        before=b.snapshot();b.push('swap');self.assertEqual(b.points[i],2);self.assertEqual(b.points.count(2),1)
        self.assertTrue(b.turn);self.assertNotIn('swap',b.legal_moves);self.assertEqual(restore(b.snapshot()).position_key(),b.position_key())
        self.assertEqual(restore(before).points[i],1)
        self.assertNotIn('swap',Board(moves=['a1']).legal_moves)
        with self.assertRaises(ValueError):Board(size=3,points=[1,1,0,0,0,0],swap=True,swap_available=True)
    def test_all_reachable_small_states_end_without_draw(self):
        for swap in (False,True):
            pending=[Board(size=3,swap=swap)];seen=set()
            while pending:
                b=pending.pop()
                if b.position_key() in seen:continue
                seen.add(b.position_key())
                if b.outcome():self.assertFalse(b.legal_moves)
                else:
                    self.assertTrue(b.legal_moves)
                    pending.extend(b.successor(m) for m in b.legal_moves)
            self.assertGreater(len(seen),100)
    def test_encoder_padding_actions_and_permutation(self):
        for b in (Board(size=4),Board(variant='kadon93',moves=['d9']),Board(size=19)):
            o=GameOfYEnvironment(b).observe();self.assertEqual(o['state'].shape,(190,19))
            n=len(b.points);self.assertEqual(float(o['state'][n:].abs().sum()),0);self.assertEqual(float(o['H'][n:].abs().sum()),0)
            for move in o['moves']:self.assertEqual(action_to_move(b,move_to_action(b,move)),move)
            reverse=encode_candidates(b,o['moves'][::-1]);torch.testing.assert_close(reverse['features'],o['candidates']['features'].flip(0))
        with self.assertRaises(ValueError):action_to_move(Board(),191)
    def test_network_backward_and_reordered_logits(self):
        b=Board(variant='kadon93',moves=['d9']);o=GameOfYEnvironment(b).observe();s=create_session(TrainingConfig(hidden_dim=8))
        p,v=s.agent(o['state'],o['H'],o['candidates']);reverse=encode_candidates(b,o['moves'][::-1]);q,_=s.agent(o['state'],o['H'],reverse)
        torch.testing.assert_close(p.flip(0),q);(-p.log_softmax(0)[-1]+v.square().sum()).backward()
        self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)
    def test_sgf_dialect_and_malformed_variations(self):
        self.assertEqual(parse_sgf('(;GM[Y]C[a\\]b]P0[id "x"];P0[0 Start P0])')[0]['C'],['a]b'])
        for text in ['(;GM[Y]','(;GM[Y](;P0[x]))','(;GM[Y])(;GM[Y])','(;GM[Y]C[a)']:
            with self.assertRaises(ValueError):parse_sgf(text)
    def test_real_corpus_filter_terminal_and_swap(self):
        human=swaps=terminal=0;sample=None
        for name,text,_ in documents(ROOT/'Data/GameOfY'):
            try:item=boardspace_game(text)
            except ValueError:continue
            if item['category']!='human_game':continue
            human+=1;swaps+='swap' in item['moves'];b=item['board']
            for m in item['moves']:b.push(m)
            if b.outcome():self.assertEqual(b.outcome().winner,item['winner']);terminal+=1
            sample=text
        self.assertEqual((human,swaps,terminal),(31,3,27))
        altered=sample.replace('GM[Y]','GM[Hex]')
        with self.assertRaises(ValueError):boardspace_game(altered)
    def test_source_hash_and_grouped_rows(self):
        from GameOfY.fetch_data import fetch
        with patch('GameOfY.fetch_data.urlopen',side_effect=AssertionError('Cached source must not redownload')):self.assertEqual(fetch(ROOT/'Data/GameOfY')['files'],53)
        rows=list(load_rows(ROOT/'Data/GameOfY/segments.jsonl'));self.assertEqual(len(rows),408);validate_splits(rows)
        for r in rows:
            b=restore(r['observation']);self.assertEqual(r['sequence_length'],8);self.assertIn(r['target'],b.legal_moves)
            self.assertEqual(b.variant,'kadon93');self.assertIn(r['value'],(-1,1))
        self.assertEqual({r['split'] for r in rows},{'train','validation','test'})
    def test_teacher_budget_and_forced_result(self):
        label=SearchTeacher(depth=1).label(winning());self.assertEqual(label['target'],'a3');self.assertEqual(label['value'],1)
        self.assertIsNone(SearchTeacher(depth=1).label(Board(size=4))['value'])
        with self.assertRaises(RuntimeError):SearchTeacher(depth=2,max_nodes=1).label(Board())
    def test_supervised_and_transactional_checkpoint(self):
        with self.temp() as folder:
            f=Path(folder);(f/'rows.json').write_text(json.dumps(fixtures()));prepare(f/'rows.json',f/'dataset.json')
            s,r=train(f/'dataset.json',f/'model',epochs=2,config=TrainingConfig(hidden_dim=8));self.assertEqual(len(r['history']),2)
            save_checkpoint(s,f/'actor.pt');other=create_session();load_checkpoint(other,f/'actor.pt')
            for a,b in zip(s.agent.parameters(),other.agent.parameters()):torch.testing.assert_close(a,b)
            payload=torch.load(f/'actor.pt',weights_only=True);payload['metadata']['game']='hex';torch.save(payload,f/'bad.pt');old=other.agent
            with self.assertRaises(ValueError):load_checkpoint(other,f/'bad.pt')
            self.assertIs(old,other.agent)
    def test_same_actor_replay_with_real_human_swap(self):
        item=None
        for _,text,_ in documents(ROOT/'Data/GameOfY'):
            try:x=boardspace_game(text)
            except ValueError:continue
            if x['category']=='human_game' and 'swap' in x['moves'] and x['metadata']['terminal_connection']:item=x;break
        self.assertIsNotNone(item);s=create_session(TrainingConfig(hidden_dim=8))
        with patch('GameOfY.self_play.select_hgnn_move',side_effect=item['moves']):game=play_game(s.agent,s.agent,board=item['board'],max_plies=94)
        self.assertTrue(game['finished']);self.assertEqual(game['winner'],item['winner']);ReplayBuffer().add_episode(game['rows'])
        for r in game['rows']:
            if not r['done']:self.assertEqual(restore(r['obs']).turn,restore(r['next']).turn)
    def test_sac_update_actor_resume_and_truncation(self):
        s=create_session(TrainingConfig(hidden_dim=8));game=play_game(s.agent,s.agent,board=Board(size=3,swap=True),max_plies=7)
        learner=DiscreteSAC(s);learner.buffer.add_episode(game['rows']);old=copy.deepcopy(learner.q1.state_dict());learner.update(2)
        self.assertTrue(any(not torch.equal(v,learner.q1.state_dict()[k]) for k,v in old.items()))
        learner.updates=32;old=copy.deepcopy(s.agent.state_dict());learner.update(2)
        self.assertTrue(any(not torch.equal(v,s.agent.state_dict()[k]) for k,v in old.items()))
        with self.temp() as folder:
            f=Path(folder);learner.save(f/'sac.pt');loaded=DiscreteSAC.from_checkpoint(f/'sac.pt');self.assertEqual(loaded.updates,33)
            learner.buffer.save(f/'replay.gz');loaded.buffer.load(f/'replay.gz');self.assertEqual(len(loaded.buffer),len(game['rows']))
        cut=play_game(s.agent,s.agent,max_plies=1);self.assertTrue(cut['truncated']);self.assertEqual(cut['rows'],[])
    def test_esp_and_report_real_small_rollouts(self):
        from GameOfY.population import ModuleESP,PopulationEvaluator
        from GameOfY.report_pipeline import run
        with self.temp() as folder:
            f=Path(folder);(f/'rows.json').write_text(json.dumps(fixtures()));prepare(f/'rows.json',f/'dataset.json')
            cfg=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6)
            esp=ModuleESP(create_session(cfg));ev=PopulationEvaluator(cfg,f/'dataset.json',max_plies=6,size=3)
            p=esp.generation_step(ev,f/'population.pt');self.assertEqual(len(p['games']),12);self.assertEqual(ModuleESP.load(f/'population.pt').generation,1)
            r=run(f/'dataset.json',f/'report',epochs=1,games=1,max_plies=6,size=3);self.assertEqual(r['completed_training_games'],1)
            with patch('GameOfY.population.play_game',return_value=dict(finished=False)):
                with self.assertRaises(RuntimeError):esp.generation_step(ev,f/'bad.pt')
            self.assertFalse((f/'bad.pt').exists())

if __name__=='__main__':unittest.main()
