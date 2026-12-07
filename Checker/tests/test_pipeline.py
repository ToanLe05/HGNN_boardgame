import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from Checker.rules import Board,owner,move_path,restore
from Checker.topology import square,square_name,PLAYABLE,PDN_INDEX,PDN_SQUARES
from Checker.encoding import board_to_tensor
from Checker.actions import encode_candidates,move_to_action,action_to_move,move_footprint
from Checker.hypergraphs import create_checker_hyperedges,piece_movement_edges
from Checker.environment import CheckerEnvironment
from Checker.config import TrainingConfig
from Checker.session import create_session
from Checker.self_play import play_game
from Checker.replay_rl import ReplayBuffer,DiscreteSAC
from Checker.checkpoints import save_checkpoint,load_checkpoint
from Checker.engine import SearchTeacher
from Checker.supervised import prepare,train,validate_splits
from Checker.pdn import import_pdn,move_to_pdn,move_from_pdn

SCRATCH=os.environ.get('CHECKER_TEST_TMP')


def position(pieces,turn=True,quiet_clock=0):
    points=[0]*64
    for name,piece in pieces.items(): points[square(name)]=piece
    return Board(points,turn,quiet_clock)


def source_rows():
    fixtures=[({'a3':1,'b4':2},'a3:c5'),({'c3':1,'d4':2},'c3:e5'),
              ({'e3':1,'f4':2},'e3:g5'),({'g3':1,'f4':2},'g3:e5'),
              ({'b2':1,'c3':2},'b2:d4'),({'f2':3,'e3':4},'f2:d4')]
    rows=[]
    for i,(pieces,move) in enumerate(fixtures):
        board=position(pieces)
        assert board.successor(move).outcome().winner is True
        rows.append(dict(game_id=f'smoke-{i}',observation=board.snapshot(),target=move,value=1,
                         source='Synthetic win-in-one fixture; plumbing only, not a benchmark'))
    return rows


class RulesTests(unittest.TestCase):
    def test_initial_geometry_and_perft(self):
        b=Board(); self.assertEqual(len(PLAYABLE),32); self.assertEqual(len(b.legal_moves),7)
        self.assertEqual(sum(p==1 for p in b.points),12); self.assertEqual(sum(p==2 for p in b.points),12)
        def perft(board,depth):
            if depth==0: return 1
            return sum(perft(board.successor(m),depth-1) for m in board.legal_moves)
        self.assertEqual([perft(b,d) for d in (1,2,3,4)],[7,49,302,1469])
        self.assertEqual(PDN_INDEX[square('g1')],1); self.assertEqual(PDN_INDEX[square('a1')],4)
        for move in b.legal_moves: self.assertEqual(action_to_move(move_to_action(move)),move)

    def test_men_forward_and_non_flying_kings(self):
        b=position({'c3':1,'b2':2,'h8':4})
        self.assertNotIn('c3:a1',b.legal_moves); self.assertNotIn('c3:d2',b.legal_moves)
        self.assertIn('c3:b4',b.legal_moves)
        b=position({'c3':3,'h8':4})
        self.assertIn('c3:b2',b.legal_moves); self.assertIn('c3:d4',b.legal_moves)
        self.assertNotIn('c3:e5',b.legal_moves)

    def test_mandatory_capture_but_not_maximum(self):
        b=position({'a3':1,'h2':1,'b4':2,'d6':2,'g3':2})
        self.assertIn('a3:c5:e7',b.legal_moves); self.assertIn('h2:f4',b.legal_moves)
        self.assertEqual({len(i.captured) for i in b.move_data.values()},{1,2})
        self.assertNotIn('a3:b4',b.legal_moves)
        self.assertNotIn('a3:c5',b.legal_moves)
        with self.assertRaises(ValueError): b.push('a3:c5')

    def test_promotion_ends_turn(self):
        b=position({'b6':1,'c7':2,'e7':2})
        self.assertEqual(b.legal_moves,('b6:d8',))
        self.assertNotIn('b6:d8:f6',b.legal_moves)
        b.push('b6:d8'); self.assertEqual(b.points[square('d8')],3); self.assertFalse(b.turn)
        b=position({'g3':2,'f2':1,'d2':1},turn=False)
        b.push('g3:e1'); self.assertEqual(b.points[square('e1')],4)

    def test_king_loop_full_routes_and_capture_identity(self):
        b=position({'c3':3,'d4':2,'f4':2,'f2':2,'d2':2})
        a='c3:e5:g3:e1:c3'; c='c3:e1:g3:e5:c3'
        self.assertIn(a,b.legal_moves); self.assertIn(c,b.legal_moves)
        self.assertNotEqual(move_to_action(a),move_to_action(c))
        ca=encode_candidates(b,[a,c])
        self.assertEqual(ca['source'][0],ca['source'][1]); self.assertEqual(ca['target'][0],ca['target'][1])
        torch.testing.assert_close(ca['related'][0],ca['related'][1])
        self.assertFalse(torch.equal(ca['features'][0],ca['features'][1]))
        for move in (a,c):
            info=b.move_data[move]
            self.assertEqual(len(info.captured),len(set(info.captured)))
            after=b.successor(move); self.assertEqual(after.points[square('c3')],3)
            self.assertEqual(sum(owner(p)==2 for p in after.points),0)
        token=move_to_pdn(b,a)
        self.assertEqual(move_from_pdn(b,token),a)
        short=f"{PDN_INDEX[square('c3')]}x{PDN_INDEX[square('c3')]}"
        with self.assertRaises(ValueError): move_from_pdn(b,short)

    def test_no_move_loss_and_no_insufficient_material_shortcut(self):
        b=position({'a7':1,'b8':4})
        self.assertFalse(b.outcome().winner); self.assertEqual(b.legal_moves,())
        b=position({'a1':3,'h8':4}); self.assertIsNone(b.outcome())
        b=position({'a3':1,'b4':4}); b.push('a3:c5'); self.assertTrue(b.outcome().winner)

    def test_draw_history_and_automatic_threshold(self):
        b=position({'a1':3,'h8':4})
        cycle=['a1:b2','h8:g7','b2:a1','g7:h8']
        for move in cycle+cycle[:3]: b.push(move)
        self.assertIsNone(b.outcome())  # no prospective draw claim action
        b.push(cycle[-1]); self.assertEqual(b.outcome().termination,'threefold_repetition')
        restored=restore(b.snapshot()); self.assertEqual(restored.counts,b.counts)
        fresh=Board(b.points,b.turn,b.quiet_clock); self.assertIsNone(fresh.outcome())
        b=position({'a1':3,'h8':4},quiet_clock=79); b.push('a1:b2')
        self.assertEqual(b.outcome().termination,'eighty_quiet_king_turns')
        with self.assertRaises(ValueError): b.push('h8:g7')

    def test_clock_resets_on_any_man_move_or_capture(self):
        b=position({'a3':1,'h8':4},quiet_clock=79); b.push('a3:b4')
        self.assertEqual(b.quiet_clock,0); self.assertIsNone(b.outcome())
        b=position({'a3':3,'b4':2,'h8':4},quiet_clock=79); b.push('a3:c5')
        self.assertEqual(b.quiet_clock,0)
        b=position({'b6':1,'c7':2,'e7':2},quiet_clock=79); b.push('b6:d8')
        self.assertEqual(b.quiet_clock,0)

    def test_invalid_input_copy_and_terminal_observation(self):
        for pieces in ({'b1':1},{'b8':1},{'a1':2}):
            with self.assertRaises(ValueError): position(pieces)
        for move in ('a3:c5:e6','a3:a3','a0:b1','b1:d3'):
            with self.assertRaises(ValueError): move_path(move)
        b=Board(); child=b.successor(b.legal_moves[0]); self.assertEqual(b.moves,())
        self.assertEqual(len(child.moves),1)
        obs=CheckerEnvironment(Board([0]*64)).observe()
        self.assertEqual(obs['H'].shape,(64,0)); self.assertEqual(obs['candidates']['features'].shape,(0,36))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_representation_permutation_and_gradient(self):
        b=Board(); obs=CheckerEnvironment(b).observe()
        self.assertEqual(obs['state'].shape,(64,16)); self.assertEqual(obs['H'].shape,(64,24))
        self.assertEqual(len(piece_movement_edges(b)),24)
        rev=encode_candidates(b,obs['moves'][::-1])
        torch.testing.assert_close(obs['candidates']['features'].flip(0),rev['features'])
        b=position({'a3':1,'b4':2,'d6':2}); path='a3:c5:e7'
        self.assertEqual(set(move_footprint(b,path)),{square(s) for s in ('a3','b4','c5','d6','e7')})
        s=create_session(TrainingConfig(hidden_dim=8))
        logits,value=s.agent(obs['state'],obs['H'],obs['candidates'])
        (-logits.log_softmax(0)[0]+value.square().sum()).backward()
        self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)

    def test_teacher_and_supervised_split(self):
        b=position({'a3':1,'b4':2}); label=SearchTeacher(depth=1).label(b)
        self.assertEqual(label['target'],'a3:c5'); self.assertEqual(label['value'],1)
        self.assertIsNone(SearchTeacher(depth=1).label(Board())['value'])
        with self.assertRaises(RuntimeError): SearchTeacher(depth=2,max_nodes=1).label(Board())
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; dataset=Path(folder)/'dataset.json'
            source.write_text(json.dumps(source_rows())); rows=prepare(source,dataset)
            _,metrics=train(dataset,Path(folder)/'model',epochs=2,config=TrainingConfig(hidden_dim=8))
            self.assertEqual(len(metrics['history']),2)
            bad=dict(rows[0],split='test' if rows[0]['split']=='train' else 'train')
            with self.assertRaises(ValueError): validate_splits(rows+[bad])

    def test_real_complete_game_sac_actor_critic_and_resume(self):
        s=create_session(TrainingConfig(hidden_dim=8))
        b=position({'a3':1,'b4':2})  # only one complete action, no policy mocking
        game=play_game(s.agent,s.agent,board=b,max_plies=1)
        self.assertTrue(game['finished']); self.assertEqual(game['moves'],['a3:c5'])
        sac=DiscreteSAC(s); sac.buffer.add_episode(game['rows'])
        self.assertEqual(sac.target(game['rows'][0]).item(),1)
        before=copy.deepcopy(sac.q1.state_dict()); sac.update(1)
        self.assertTrue(any(not torch.equal(v,sac.q1.state_dict()[k]) for k,v in before.items()))
        # Two legal winning routes give the actor a nontrivial distribution.
        loop=position({'c3':3,'d4':2,'f4':2,'f2':2,'d2':2})
        game2=play_game(s.agent,s.agent,board=loop,max_plies=1)
        sac.buffer.add_episode(game2['rows']); sac.updates=32
        before=copy.deepcopy(s.agent.state_dict()); sac.update(8)
        self.assertTrue(any(not torch.equal(v,s.agent.state_dict()[k]) for k,v in before.items()))
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path=Path(folder)/'sac.pt'; sac.save(path); resumed=DiscreteSAC.from_checkpoint(path)
            self.assertEqual(resumed.updates,33)
            replay=Path(folder)/'replay.gz'; sac.buffer.save(replay); resumed.buffer.load(replay)
            self.assertEqual(len(resumed.buffer),2)
            ReplayBuffer().save(replay); resumed.buffer.load(replay); self.assertEqual(len(resumed.buffer),0)
            path=Path(folder)/'actor.pt'; save_checkpoint(s,path)
            other=create_session(); load_checkpoint(other,path)
            for a,b in zip(s.agent.parameters(),other.agent.parameters()): torch.testing.assert_close(a,b)
            payload=torch.load(path,weights_only=True); payload['metadata']['game']='chess'; torch.save(payload,path)
            original=other.agent
            with self.assertRaises(ValueError): load_checkpoint(other,path)
            self.assertIs(other.agent,original)

    def test_two_turn_rewards_draw_episode_and_truncation(self):
        s=create_session(TrainingConfig(hidden_dim=8))
        b=position({'a1':3,'h8':4},quiet_clock=78)
        with patch('Checker.self_play.select_hgnn_move',side_effect=['a1:b2','h8:g7']):
            game=play_game(s.agent,s.agent,board=b,max_plies=2)
        ReplayBuffer().add_episode(game['rows'])
        self.assertTrue(game['finished']); self.assertEqual([r['reward'] for r in game['rows']],[0,0])
        cut=play_game(s.agent,s.agent,max_plies=1)
        self.assertTrue(cut['truncated']); self.assertEqual(cut['rows'],[])
        with self.assertRaises(ValueError): ReplayBuffer().add_episode([])

    def test_same_player_nonterminal_successors(self):
        s=create_session(TrainingConfig(hidden_dim=8))
        b=position({'a1':3,'h8':4})
        sequence=['a1:b2','h8:g7','b2:a1','g7:h8']*2
        with patch('Checker.self_play.select_hgnn_move',side_effect=sequence):
            game=play_game(s.agent,s.agent,board=b,max_plies=8)
        buffer=ReplayBuffer(); buffer.add_episode(game['rows'])
        for row in game['rows']:
            if not row['done']: self.assertEqual(restore(row['obs']).turn,restore(row['next']).turn)
        bad=copy.deepcopy(game['rows']); bad[0]['next']=b.successor(sequence[0]).snapshot()
        with self.assertRaises(ValueError): buffer.add_episode(bad)

    def test_pdn_import_variations_results_and_errors(self):
        b=Board(); tokens=[]
        for _ in range(6):
            move=b.legal_moves[0]; tokens.append(move_to_pdn(b,move)); b.push(move)
        text='[GameType "21"]\n[Result "*"]\n1. '+tokens[0]+' {note} ('+tokens[0]+') '+tokens[1]+' $1 2. '+' '.join(tokens[2:])+' *'
        rows=import_pdn(text)
        self.assertEqual(len(rows),6); self.assertTrue(all(r['value'] is None for r in rows))
        self.assertEqual([r['target'] for r in rows],list(b.moves))
        rows=import_pdn('[GameType "21"] [Result "1-0"] 1. '+tokens[0]+' 1-0')
        self.assertEqual(rows[0]['value'],1)
        for bad in ('[GameType "20"] 1. 9-13 *','[GameType "21"] [FEN "B:W:B"] 1. 9-13 *',
                    '[GameType "21"] 1. nonsense *','[GameType "21"] 1. 9-13 ( 22-18 *'):
            with self.assertRaises(ValueError): import_pdn(bad)

    def test_population_and_report_pipeline(self):
        from Checker.population import ModuleESP,PopulationEvaluator
        from Checker.report_pipeline import run
        b=position({'a3':1,'b4':2})
        def finish(p1,p2,**kwargs): return play_game(p1,p2,board=b,max_plies=1)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; dataset=Path(folder)/'dataset.json'
            source.write_text(json.dumps(source_rows())); prepare(source,dataset)
            config=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,
                                  evolution_top_k=2,fitness_self_play_games=6)
            esp=ModuleESP(create_session(config)); evaluator=PopulationEvaluator(config,dataset,max_plies=1)
            with patch('Checker.population.play_game',side_effect=finish):
                payload=esp.generation_step(evaluator,Path(folder)/'population.pt')
            self.assertEqual(len(payload['games']),12); self.assertEqual(len(payload['top_agents']),2)
            self.assertEqual(ModuleESP.load(Path(folder)/'population.pt').generation,1)
            with patch('Checker.report_pipeline.play_game',side_effect=finish):
                report=run(dataset,Path(folder)/'report',epochs=1,games=1,max_plies=1)
            self.assertEqual(report['completed_training_games'],1)
            self.assertIsNone(report['supervised']['test']); self.assertIsNotNone(report['final_test'])
            with patch('Checker.population.play_game',return_value=dict(finished=False)):
                with self.assertRaises(RuntimeError): esp.generation_step(evaluator,Path(folder)/'fail.pt')
            self.assertFalse((Path(folder)/'fail.pt').exists())


if __name__=='__main__': unittest.main()
