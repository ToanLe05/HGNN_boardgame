import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import torch

from Xiangqi.rules import Board, STARTING_FEN, square, square_name, endpoints, restore
from Xiangqi.actions import encode_candidates, move_footprint, move_to_action, action_to_move
from Xiangqi.encoding import board_to_tensor, STATE_FEATURE_DIM
from Xiangqi.hypergraphs import create_xiangqi_hyperedges, piece_movement_edges
from Xiangqi.config import TrainingConfig
from Xiangqi.session import create_session
from Xiangqi.self_play import play_game
from Xiangqi.replay_rl import ReplayBuffer, DiscreteSAC
from Xiangqi.checkpoints import save_checkpoint, load_checkpoint
from Xiangqi.supervised import prepare, train, validate_splits

# Test output follows borrowed-device preference when configured by the caller.
SCRATCH = os.environ.get('XIANGQI_TEST_TMP')


def position(extra, turn='w', kings=('e1','e10')):
    pieces = {square(kings[0]): 'K', square(kings[1]): 'k'}
    pieces.update({square(s):p for s,p in extra.items()})
    rows = []
    for rank in reversed(range(10)):
        text, empty = '', 0
        for file in range(9):
            p = pieces.get(rank*9+file)
            if p:
                if empty: text += str(empty); empty=0
                text += p
            else: empty += 1
        if empty: text += str(empty)
        rows.append(text)
    return '/'.join(rows)+f' {turn} - - 0 1'


class RulesTests(unittest.TestCase):
    def test_start_perft_and_coordinates(self):
        b=Board()
        self.assertEqual(len(b.legal_moves),44)
        self.assertEqual(sum(len(b.successor(m).legal_moves) for m in b.legal_moves),1920)
        self.assertEqual(square_name(89),'i10')
        self.assertEqual(endpoints('h3h10'),(25,88))
        for m in b.legal_moves: self.assertEqual(action_to_move(move_to_action(m)),m)
        for bad in ('a0','j1','a11','a01'):
            with self.assertRaises(ValueError): square(bad)

    def test_horse_leg_and_elephant_eye(self):
        b=Board(position({'e5':'P','b1':'N','b2':'P','c1':'B','d2':'P'}))
        self.assertNotIn('b1c3',b.legal_moves)
        self.assertNotIn('c1e3',b.legal_moves)
        self.assertNotIn('b1d2',Board(position({'e5':'P','b1':'N','c1':'B'})).legal_moves)
        free=Board(position({'e5':'P','b1':'N','c1':'B'}))
        self.assertIn(square('b2'),move_footprint(free,'b1c3'))
        self.assertIn(square('d2'),move_footprint(free,'c1e3'))

    def test_cannon_screen(self):
        b=Board(position({'e5':'P','a3':'C','a5':'P','a8':'r'}))
        self.assertIn('a3a8',b.legal_moves)
        self.assertNotIn('a3a6',b.legal_moves)
        self.assertIn(square('a5'),move_footprint(b,'a3a8'))
        self.assertNotIn('a3a8',Board(position({'e5':'P','a3':'C','a8':'r'})).legal_moves)
        self.assertNotIn('a3a8',Board(position({'e5':'P','a3':'C','a5':'P','a6':'p','a8':'r'})).legal_moves)

    def test_soldier_river_and_palace(self):
        b=Board(position({'e5':'P','a5':'P'}))
        self.assertNotIn('a5b5',b.legal_moves)
        b=Board(position({'e5':'P','a6':'P'}))
        self.assertIn('a6b6',b.legal_moves)
        self.assertNotIn('a6a5',b.legal_moves)
        self.assertNotIn('e1e4',b.legal_moves)
        b=Board(position({'e5':'P','a5':'B'}))
        self.assertNotIn('a5c7',b.legal_moves)
        b=Board(position({'e5':'P','d1':'A'}))
        self.assertIn('d1e2',b.legal_moves)
        self.assertNotIn('d1c2',b.legal_moves)

    def test_flying_general_and_stalemate(self):
        b=Board(position({'e5':'C'}))
        self.assertNotIn('e5d5',b.legal_moves)
        b=Board('4k4/3R1R3/9/9/9/9/9/9/9/3K5 b - - 0 1')
        self.assertFalse(b.is_check())
        self.assertEqual(b.outcome().termination,'stalemate_loss')
        self.assertTrue(b.outcome().winner)
        with self.assertRaises(ValueError): b.push('e10e9')

    def test_history_repetition_and_chase(self):
        # Independent harmless horse cycle returns to start three times.
        b=Board(moves=['b1c3','b10c8','c3b1','c8b10']*2)
        self.assertIsNone(b.outcome().winner)
        restored=restore(b.snapshot())
        self.assertEqual(restored.position_counts(),b.position_counts())
        # Upstream engine regression: cannon chase loses for red.
        b=Board('5k3/9/9/5C3/5c3/5C3/9/9/5p3/4K4 w - - 0 1',
                ['f5d5','f6d6','d5f5','d6f6']*2)
        self.assertFalse(b.outcome().winner)
        # Perpetual soldier check loses for black (side-to-move score > 0).
        b=Board('3k5/9/9/9/9/5p3/9/5p3/5K3/5C3 w - - 0 1',
                ['f2e2','f3e3','e2f2','e3f3']*2)
        self.assertTrue(b.outcome().winner)

    def test_invalid_input(self):
        for fen in ('bad','9/9/9/9/9/9/9/9/9/9 w - - 0 1',STARTING_FEN.replace(' w ',' x ')):
            with self.assertRaises(ValueError): Board(fen)
        b=Board()
        with self.assertRaises(ValueError): b.push('e1e9')


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_representation_order_and_gradient(self):
        b=Board(); moves=b.legal_moves
        x=board_to_tensor(b); H=create_xiangqi_hyperedges(b)
        self.assertEqual(x.shape,(90,STATE_FEATURE_DIM))
        self.assertEqual(H.shape,(90,32))
        self.assertEqual(len(piece_movement_edges(b)),32)
        c=encode_candidates(b,moves)
        backwards=encode_candidates(b,moves[::-1])
        torch.testing.assert_close(c['features'].flip(0),backwards['features'])
        self.assertEqual(encode_candidates(b,[])['related'].shape,(0,90))
        with self.assertRaises(ValueError): encode_candidates(b,['e1e9'])
        s=create_session(TrainingConfig(hidden_dim=8))
        logits,value=s.agent(x,H,c)
        self.assertEqual(tuple(logits.shape),(44,))
        (-logits.log_softmax(0)[0]+value.square().sum()).backward()
        self.assertGreater(float(s.agent.skip.weight.grad.abs().sum()),0)

    def test_checkpoint_transaction(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path=Path(folder)/'agent.pt'
            s=create_session(TrainingConfig(hidden_dim=8)); s.completed_games=3
            save_checkpoint(s,path)
            other=create_session(); load_checkpoint(other,path)
            self.assertEqual(other.completed_games,3)
            for a,b in zip(s.agent.parameters(),other.agent.parameters()): torch.testing.assert_close(a,b)
            payload=torch.load(path,weights_only=True); payload['metadata']['game']='chess'; torch.save(payload,path)
            original=other.agent
            with self.assertRaises(ValueError): load_checkpoint(other,path)
            self.assertIs(other.agent,original)

    def test_complete_game_sac_and_truncation(self):
        # Red has several mate/stalemate moves. Force mate by deterministic helper.
        from unittest.mock import patch
        fen=position({'a8':'R','d9':'R','e5':'P'})
        board=Board(fen)
        finishing=[m for m in board.legal_moves if board.successor(m).outcome() is not None]
        self.assertTrue(finishing)
        s=create_session(TrainingConfig(hidden_dim=8))
        with patch('Xiangqi.self_play.select_hgnn_move',return_value=finishing[0]):
            game=play_game(s.agent,s.agent,board=board,max_plies=1)
        self.assertTrue(game['finished'])
        sac=DiscreteSAC(s)
        sac.buffer.add_episode(game['rows'])
        self.assertEqual(sac.target(game['rows'][0]).item(),1)
        before=copy.deepcopy(sac.q1.state_dict())
        self.assertIsNotNone(sac.update(1))
        self.assertTrue(any(not torch.equal(v,sac.q1.state_dict()[k]) for k,v in before.items()))
        sac.updates=32
        actor_before=copy.deepcopy(s.agent.state_dict())
        sac.update(1)
        self.assertTrue(any(not torch.equal(v,s.agent.state_dict()[k]) for k,v in actor_before.items()))
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path=Path(folder)/'sac.pt'; sac.save(path)
            resumed=DiscreteSAC.from_checkpoint(path)
            self.assertEqual(resumed.updates,sac.updates)
            sac.buffer.save(Path(folder)/'replay.gz'); resumed.buffer.load(Path(folder)/'replay.gz')
            self.assertEqual(len(resumed.buffer),1)
        truncated=play_game(s.agent,s.agent,max_plies=1)
        self.assertTrue(truncated['truncated']); self.assertEqual(truncated['rows'],[])
        with self.assertRaises(ValueError): sac.buffer.add_episode([])

    def test_two_ply_replay(self):
        from unittest.mock import patch
        moves=['b1c3','b10c8','c3b1','c8b10']*2
        s=create_session(TrainingConfig(hidden_dim=8))
        with patch('Xiangqi.self_play.select_hgnn_move',side_effect=moves):
            game=play_game(s.agent,s.agent,max_plies=8)
        buffer=ReplayBuffer(); buffer.add_episode(game['rows'])
        for row in game['rows']:
            if not row['done']:
                self.assertEqual(restore(row['obs']).turn,restore(row['next']).turn)
        bad=copy.deepcopy(game['rows']); bad[0]['next']=Board(moves=moves[:1]).snapshot()
        with self.assertRaises(ValueError): buffer.add_episode(bad)

    def test_supervised_train_and_split_leakage(self):
        rows=[]
        for i,move in enumerate(['a4a5','c4c5','e4e5','g4g5','i4i5','b1c3']):
            b=Board(moves=[move])
            rows.append(dict(game_id=str(i),fen=b.root_fen,moves=b.moves,target=b.legal_moves[0],value=0))
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; dataset=Path(folder)/'dataset.json'
            source.write_text(json.dumps(rows))
            prepared=prepare(source,dataset)
            session,metrics=train(dataset,Path(folder)/'model',epochs=2,config=TrainingConfig(hidden_dim=8))
            self.assertEqual(len(metrics['history']),2)
            self.assertTrue((Path(folder)/'model'/'supervised_best.pt').exists())
            duplicate=dict(prepared[0],split='test' if prepared[0]['split']=='train' else 'train')
            with self.assertRaises(ValueError): validate_splits(prepared+[duplicate])


class IntegrationTests(unittest.TestCase):
    def test_uci_teacher_coordinate_conventions(self):
        from unittest.mock import Mock
        from Xiangqi.engine import UCIEngine
        for zero_based, move in ((False,'h3h10'),(True,'h2h9')):
            engine=object.__new__(UCIEngine)
            engine.zero_based_ranks=zero_based
            engine.send=Mock()
            engine.until=Mock(side_effect=[['readyok'],['info score cp 120 pv '+move,'bestmove '+move]])
            label=engine.label(Board())
            self.assertEqual(label['target'],'h3h10')
            self.assertAlmostEqual(label['value'],__import__('math').tanh(.2))

    def test_population_and_report_pipeline(self):
        from unittest.mock import patch
        from Xiangqi.population import ModuleESP, PopulationEvaluator
        from Xiangqi.report_pipeline import run
        torch.set_num_threads(1)
        rows=[]
        for i,pawn in enumerate(('a4','b4','c4','f4','g4','h4')):
            fen=position({'a8':'R','d9':'R','e5':'P',pawn:'P'})
            board=Board(fen)
            target=next(m for m in board.legal_moves if board.successor(m).outcome() is not None)
            rows.append(dict(game_id=str(i),fen=fen,moves=[],target=target,value=1))
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            source=Path(folder)/'source.json'; source.write_text(json.dumps(rows))
            dataset=Path(folder)/'dataset.json'; prepare(source,dataset)
            config=TrainingConfig(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,
                                  evolution_top_k=2,fitness_self_play_games=6)
            esp=ModuleESP(create_session(config))
            evaluator=PopulationEvaluator(config,dataset,max_plies=1)
            def finish(red,black,**kwargs):
                b=Board(rows[0]['fen'])
                with patch('Xiangqi.self_play.select_hgnn_move',return_value=rows[0]['target']):
                    return play_game(red,black,board=b,max_plies=1)
            with patch('Xiangqi.population.play_game',side_effect=finish):
                payload=esp.generation_step(evaluator,Path(folder)/'population.pt')
            self.assertEqual(len(payload['games']),12)
            self.assertEqual(len(payload['top_agents']),2)
            resumed=ModuleESP.load(Path(folder)/'population.pt')
            self.assertEqual(resumed.generation,1)
            with patch('Xiangqi.report_pipeline.play_game',side_effect=finish):
                report=run(dataset,Path(folder)/'report',epochs=1,games=1,max_plies=1)
            self.assertEqual(report['completed_training_games'],1)
            self.assertIsNone(report['supervised']['test'])
            self.assertIsNotNone(report['final_test'])


if __name__=='__main__': unittest.main()
