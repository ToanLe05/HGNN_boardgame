import copy
import itertools
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch,Mock
import torch
from sgfmill import boards

from Go.rules import Board,PASS,point_name,parse_point,restore
from Go.environment import GoEnvironment
from Go.encoding import board_to_tensor,STATE_FEATURE_DIM
from Go.actions import encode_candidates,move_to_action,action_to_move,move_footprint
from Go.hypergraphs import create_go_hyperedges,go_hyperedges
from Go.config import TrainingConfig
from Go.session import create_session
from Go.self_play import play_game
from Go.replay_rl import ReplayBuffer,DiscreteSAC
from Go.checkpoints import save_checkpoint,load_checkpoint
from Go.supervised import prepare,train,validate_splits

SCRATCH=os.environ.get('GO_TEST_TMP')


def setup_board(black=(),white=(),size=5,komi=.5,turn=True):
    setup=[(parse_point(p,size),1) for p in black]+[(parse_point(p,size),-1) for p in white]
    return Board(size,komi,setup,turn)


def pass_agent(session):
    # Use the shared candidate scorer's pass feature to force pass greedily.
    with torch.no_grad():
        for p in session.agent.parameters(): p.zero_()
        session.agent.policy_head[0].weight[0,3*session.config.hidden_dim]=10
        session.agent.policy_head[-1].weight[0,0]=1
    return session.agent


def source_rows():
    rows=[]
    for i,move in enumerate(('A1','B1','C1','D1','E1','A2')):
        b=Board(5,.5,moves=[move])
        rows.append(dict(game_id=f'smoke-{i}',observation=b.snapshot(),target=PASS,value=None,
                         source='Synthetic legal-position fixture; pass label tests plumbing only'))
    return rows


class RulesTests(unittest.TestCase):
    def test_coordinates_initial_and_pass(self):
        b=Board(); self.assertEqual(len(b.legal_moves),362)
        self.assertEqual(point_name(360,19),'T19')
        self.assertEqual(parse_point('J1',19),8)
        for move in b.legal_moves: self.assertEqual(action_to_move(move_to_action(move)),move)
        for bad in ('I1','A0','a1','T20','A01'):
            with self.assertRaises(ValueError): parse_point(bad,19)
        b.push(PASS); self.assertIsNone(b.outcome()); b.push(PASS)
        self.assertFalse(b.outcome().winner); self.assertEqual(b.legal_moves,[])
        self.assertEqual(b.area,(0.,7.5))
        with self.assertRaises(ValueError): b.push('A1')

    def test_groups_and_unique_liberties(self):
        b=setup_board(['B2','C2','B3'])
        stones,liberties=b.group_map[parse_point('B2',5)]
        self.assertEqual(len(stones),3); self.assertEqual(len(liberties),7)
        self.assertNotIn(parse_point('C3',5),stones)
        self.assertEqual(sum(parse_point('C3',5)==p for p in liberties),1)
        diagonal=setup_board(['A1','B2'])
        self.assertEqual(len(diagonal.groups),2)

    def test_capture_and_capture_before_suicide(self):
        b=setup_board(['B1','A2','C2'],['B2'])
        b.push('B3'); self.assertEqual(b.points[parse_point('B2',5)],0)
        self.assertEqual(b.last_capture,(parse_point('B2',5),))
        # White corner group is removed first, so the capturing move survives.
        b=setup_board(['C1','B2','A3'],['B1','A2'])
        b.push('A1')
        self.assertEqual(len(b.last_capture),2)
        self.assertEqual(b.points[0],1)

    def test_suicide_and_multi_stone_suicide(self):
        b=setup_board([],['B1','A2','C2','B3'])
        self.assertNotIn('B2',b.legal_moves)  # unchanged placement violates PSK
        b=setup_board(['B2'],['A2','C2','B1','A3','C3','B4'])
        self.assertIn('B3',b.legal_moves)
        b.push('B3')
        self.assertEqual(set(b.last_self_capture),{parse_point('B2',5),parse_point('B3',5)})

    def test_ko_superko_history_and_pass_reset(self):
        b=setup_board(['C2','B3','C4'],['C3','D2','D4','E3'])
        b.push('D3')
        self.assertNotIn('C3',b.legal_moves)
        fresh=Board(5,.5,[(i,p) for i,p in enumerate(b.points) if p],turn=False)
        self.assertIn('C3',fresh.legal_moves)
        self.assertEqual(b.position_key(),fresh.position_key())
        self.assertEqual(restore(b.snapshot()).legal_moves,b.legal_moves)
        # A pass doesn't erase PSK history. An intervening pass then placement
        # resets the two-pass ending counter.
        b.push(PASS); b.push('A5')
        self.assertEqual(b.consecutive_passes,0)
        self.assertEqual(len(b.seen),3)

    def test_superko_forbids_a_long_cycle(self):
        moves='A1 C1 B1 C2 B2 B3 A3 A2 B2 A1 B1 C3 B2 A3 B1 A3 A2 C1 A1 B3 C3 A3 B3 C2 A3 C1 C2 C1'.split()
        b=Board(3,0,moves=moves)
        repeated=b.trial(parse_point('A1',3))[0]
        self.assertEqual(repeated,Board(3,0,moves=moves[:2]).points)
        self.assertNotEqual(repeated,Board(3,0,moves=moves[:-1]).points)
        self.assertNotIn('A1',b.legal_moves)
        with self.assertRaises(ValueError): b.push('A1')
        self.assertNotIn('A1',restore(b.snapshot()).legal_moves)

    def test_area_neutral_komi_and_tie(self):
        b=setup_board(['A2'],['C2'],size=3,komi=0)
        self.assertEqual(b.area,(1.,1.))  # shared empty region is neutral
        b.push(PASS); b.push(PASS); self.assertIsNone(b.outcome().winner)
        b=setup_board(['B1','A2','C2','B3'],size=3,komi=.5)
        self.assertEqual(b.area,(9.,.5))
        b.push(PASS); b.push(PASS); self.assertTrue(b.outcome().winner)

    def test_invalid_setup_and_copy(self):
        for kwargs in (dict(size=1),dict(size=True),dict(komi=float('nan')),
                       dict(setup=[(0,1),(0,-1)]),dict(size=2,setup=[(0,1),(1,1),(2,1),(3,1)])):
            with self.assertRaises(ValueError): Board(**kwargs)
        b=Board(5); child=b.successor('A1')
        self.assertEqual(b.moves,()); self.assertEqual(child.moves,('A1',))
        with self.assertRaises(ValueError): child.push('A1')
        bad=b.snapshot(); bad['representation']='chess'
        with self.assertRaises(ValueError): restore(bad)

    def test_exhaustive_2x2_captures_against_sgfmill(self):
        checked=0
        for points in itertools.product((-1,0,1),repeat=4):
            try: b=Board(2,0,[(i,p) for i,p in enumerate(points) if p])
            except ValueError: continue
            for color in (True,False):
                b.turn=color
                for point,p in enumerate(points):
                    if p: continue
                    oracle=boards.Board(2)
                    oracle.apply_setup({divmod(i,2) for i,v in enumerate(points) if v==1},
                                       {divmod(i,2) for i,v in enumerate(points) if v==-1},set())
                    r,c=divmod(point,2); oracle.play(r,c,'b' if color else 'w')
                    expected=tuple(1 if oracle.get(r,c)=='b' else -1 if oracle.get(r,c)=='w' else 0
                                   for r in range(2) for c in range(2))
                    self.assertEqual(b.trial(point)[0],expected); checked+=1
        self.assertGreater(checked,100)

    def test_seeded_game_against_sgfmill(self):
        rng=random.Random(1729); b=Board(5); oracle=boards.Board(5)
        for _ in range(100):
            plays=[m for m in b.legal_moves if m!=PASS]
            if not plays: break
            move=rng.choice(plays); point=parse_point(move,5); r,c=divmod(point,5)
            oracle.play(r,c,'b' if b.turn else 'w'); b.push(move)
            expected=tuple(1 if oracle.get(r,c)=='b' else -1 if oracle.get(r,c)=='w' else 0
                           for r in range(5) for c in range(5))
            self.assertEqual(b.points,expected)


class RepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_features_hyperedges_pass_and_order(self):
        b=setup_board(['B2','C2'],['D4'])
        obs=GoEnvironment(b).observe()
        self.assertEqual(obs['state'].shape,(25,STATE_FEATURE_DIM))
        self.assertEqual(obs['H'].shape,(25,29))
        self.assertEqual(create_go_hyperedges().shape,(361,361))
        stones,libs=b.group_map[parse_point('B2',5)]
        self.assertIn(tuple(sorted(stones|libs)),go_hyperedges(b))
        c=obs['candidates']; rev=encode_candidates(b,obs['moves'][::-1])
        torch.testing.assert_close(c['features'].flip(0),rev['features'])
        self.assertEqual(int(c['source'][-1]),-1); self.assertEqual(int(c['target'][-1]),-1)
        self.assertTrue(c['related'][-1].all())
        self.assertEqual(encode_candidates(b,[])['features'].shape,(0,7))
        s=create_session(TrainingConfig(board_size=5,komi=.5,hidden_dim=8))
        logits,value=s.agent(obs['state'],obs['H'],c)
        (-logits.log_softmax(0)[-1]+value.square().sum()).backward()
        self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)
        with self.assertRaises(ValueError): encode_candidates(b,['B2'])


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_checkpoint_game_size_and_transaction(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path=Path(folder)/'actor.pt'
            s=create_session(TrainingConfig(board_size=5,komi=.5,hidden_dim=8)); s.completed_games=2
            save_checkpoint(s,path)
            other=create_session(); load_checkpoint(other,path)
            self.assertEqual(other.config.board_size,5); self.assertEqual(other.config.komi,.5)
            self.assertEqual(other.completed_games,2)
            for a,b in zip(s.agent.parameters(),other.agent.parameters()): torch.testing.assert_close(a,b)
            payload=torch.load(path,weights_only=True); payload['metadata']['game']='xiangqi'; torch.save(payload,path)
            original=other.agent
            with self.assertRaises(ValueError): load_checkpoint(other,path)
            self.assertIs(other.agent,original)

    def test_two_pass_game_and_reward_signs(self):
        s=create_session(TrainingConfig(board_size=5,komi=.5,hidden_dim=8))
        agent=pass_agent(s)
        game=play_game(agent,agent,board=Board(5,.5),temperature=0,max_plies=2)
        self.assertTrue(game['finished']); self.assertEqual(game['moves'],[PASS,PASS])
        buffer=ReplayBuffer(); buffer.add_episode(game['rows'])
        self.assertEqual([r['reward'] for r in game['rows']],[-1,1])
        cut=play_game(agent,agent,board=Board(5,.5),temperature=0,max_plies=1)
        self.assertTrue(cut['truncated']); self.assertEqual(cut['rows'],[])
        with self.assertRaises(ValueError): buffer.add_episode([])

    def test_same_player_sac_updates_and_resume(self):
        s=create_session(TrainingConfig(board_size=5,komi=.5,hidden_dim=8))
        with patch('Go.self_play.select_hgnn_move',side_effect=['A1','B1',PASS,PASS]):
            game=play_game(s.agent,s.agent,board=Board(5,.5),max_plies=4)
        sac=DiscreteSAC(s); sac.buffer.add_episode(game['rows'])
        for row in game['rows']:
            if not row['done']: self.assertEqual(restore(row['obs']).turn,restore(row['next']).turn)
            else: self.assertEqual(float(sac.target(row)),row['reward'])
        before=copy.deepcopy(sac.q1.state_dict()); sac.update(4)
        self.assertTrue(any(not torch.equal(v,sac.q1.state_dict()[k]) for k,v in before.items()))
        sac.updates=32; before=copy.deepcopy(s.agent.state_dict()); sac.update(4)
        self.assertTrue(any(not torch.equal(v,s.agent.state_dict()[k]) for k,v in before.items()))
        bad=copy.deepcopy(game['rows']); bad[0]['next']=Board(5,.5,moves=['A1']).snapshot()
        with self.assertRaises(ValueError): sac.buffer.add_episode(bad)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path=Path(folder)/'sac.pt'; sac.save(path); resumed=DiscreteSAC.from_checkpoint(path)
            self.assertEqual(resumed.session.config.board_size,5); self.assertEqual(resumed.updates,sac.updates)
            replay=Path(folder)/'replay.gz'; sac.buffer.save(replay); resumed.buffer.load(replay)
            self.assertEqual(len(resumed.buffer),len(game['rows']))
            empty=ReplayBuffer(); empty.save(replay); resumed.buffer.load(replay)
            self.assertEqual(len(resumed.buffer),0)

    def test_supervised_split_dedup_and_train(self):
        rows=source_rows()
        # Common opening examples must be removed across splits, not merge all games.
        rows += [dict(game_id=r['game_id'],observation=Board(5,.5).snapshot(),target='A1',value=None) for r in rows]
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; dataset=Path(folder)/'dataset.json'; source.write_text(json.dumps(rows))
            prepared=prepare(source,dataset); validate_splits(prepared)
            manifest=json.loads(dataset.with_suffix('.manifest.json').read_text(encoding='utf-8'))
            self.assertGreater(manifest['dropped_cross_split_positions'],0)
            session,report=train(dataset,Path(folder)/'model',epochs=2,config=TrainingConfig(board_size=5,komi=.5,hidden_dim=8))
            self.assertIsNone(report['test']['value_mse'])
            duplicate=dict(prepared[0],split='test' if prepared[0]['split']=='train' else 'train')
            with self.assertRaises(ValueError): validate_splits(prepared+[duplicate])

    def test_sgf_import_rules_values_handicap_and_variations(self):
        from Go.sgf_data import import_game
        data=b'(;GM[1]FF[4]SZ[5]KM[0.5]RU[Japanese]RE[W+R];B[aa](;W[bb])(;W[cc]))'
        rows=import_game(data)
        self.assertEqual(len(rows),2); self.assertIsNone(rows[0]['value'])
        self.assertEqual(rows[0]['target'],'A5'); self.assertEqual(rows[1]['target'],'B4')
        data=b'(;GM[1]FF[4]SZ[5]KM[0.5]RU[Tromp-Taylor]RE[W+0.5];B[];W[])'
        rows=import_game(data)
        self.assertEqual([r['value'] for r in rows],[-1,1])
        rows=import_game(b'(;GM[1]SZ[5]KM[0.5]HA[2]AB[aa][ee];W[cc])')
        self.assertFalse(restore(rows[0]['observation']).turn)
        with self.assertRaises(ValueError): import_game(b'(;GM[1]SZ[5];B[aa])')
        with self.assertRaises(ValueError): import_game(b'(;GM[1]SZ[5]KM[7.5];B[aa];B[bb])')
        with self.assertRaises(ValueError): import_game(b'(;GM[1]SZ[5]KM[7.5];B[aa];AB[bb])')

    def test_gtp_teacher_history_pass_and_illegal_response(self):
        from Go.engine import GTPTeacher
        teacher=object.__new__(GTPTeacher)
        teacher.command=Mock(side_effect=['','','','','','PASS'])
        b=Board(5,.5,moves=['A1'])
        label=teacher.label(b)
        self.assertEqual(label['target'],PASS); self.assertIsNone(label['value'])
        self.assertIn(unittest.mock.call('play B A1'),teacher.command.call_args_list)
        teacher.command=Mock(return_value='resign')
        with self.assertRaises(ValueError): teacher.label(Board(5,.5))

    def test_population_real_pass_games_and_report(self):
        from Go.population import ModuleESP,PopulationEvaluator
        from Go.report_pipeline import run
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; dataset=Path(folder)/'dataset.json'
            source.write_text(json.dumps(source_rows())); prepare(source,dataset)
            config=TrainingConfig(board_size=5,komi=.5,hidden_dim=8,subpopulation_size=2,
                                  collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6)
            session=create_session(config); pass_agent(session)
            esp=ModuleESP(session); evaluator=PopulationEvaluator(config,dataset,max_plies=2)
            payload=esp.generation_step(evaluator,Path(folder)/'population.pt')
            self.assertEqual(len(payload['games']),12); self.assertEqual(len(payload['top_agents']),2)
            self.assertTrue(all(r['games']==6 and r['black_games']==3 and r['white_games']==3 for r in payload['records']))
            resumed=ModuleESP.load(Path(folder)/'population.pt')
            self.assertEqual(resumed.generation,1); self.assertEqual(resumed.config.board_size,5)
            with patch('Go.report_pipeline.play_game',side_effect=lambda a,b,**kw: play_game(session.agent,session.agent,board=kw['board'],temperature=0,max_plies=2)):
                report=run(dataset,Path(folder)/'report',epochs=1,games=1,max_plies=2)
            self.assertEqual(report['completed_training_games'],1)
            self.assertIsNone(report['supervised']['test']); self.assertIsNotNone(report['final_test'])
            hashes=copy.deepcopy(esp.subpopulations)
            with patch('Go.population.play_game',return_value=dict(finished=False)):
                with self.assertRaises(RuntimeError): esp.generation_step(evaluator,Path(folder)/'fail.pt')
            self.assertFalse((Path(folder)/'fail.pt').exists())
            self.assertEqual(esp.generation,1)


if __name__=='__main__': unittest.main()
