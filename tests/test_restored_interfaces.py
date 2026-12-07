"""Cross-module contracts restored from the current project's documentation."""
from pathlib import Path
import importlib.util,math,sys,tempfile,unittest
import torch
from Shogi.records import rows_from_record
from Shogi.rules import Board
from Shogi.usi_engine import USIEngine

class RestoredInterfaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_record_unknown_result_and_invalid_external_result(self):
        item=dict(game_id='source',moves=['7g7f','3c3d'],source='test fixture')
        rows=rows_from_record(item)
        self.assertEqual([r['target'] for r in rows],item['moves'])
        self.assertTrue(all(r['value']is None for r in rows))
        with self.assertRaises(ValueError):rows_from_record(dict(item,result='sente'))
        with self.assertRaises(ValueError):rows_from_record(dict(item,moves=['7g7a']))
    def test_record_external_result_has_side_to_move_values(self):
        rows=rows_from_record(dict(game_id='resignation',moves=['7g7f','3c3d'],result='sente',adjudicated=True))
        self.assertEqual([r['value'] for r in rows],[1,-1])
    def test_usi_process_handshake_history_and_score(self):
        script="""import sys
for command in sys.stdin:
    command=command.strip()
    if command=='usi':print('usiok',flush=True)
    elif command=='isready':print('readyok',flush=True)
    elif command.startswith('position '):
        if not command.endswith(' moves 7g7f'):raise ValueError('Root history was not preserved')
    elif command.startswith('go '):
        print('info score cp 120 pv 3c3d',flush=True)
        print('bestmove 3c3d',flush=True)
    elif command=='quit':break
"""
        with USIEngine([sys.executable,'-u','-c',script],nodes=16,timeout=5) as engine:
            label=engine.label(Board(moves=['7g7f']))
        self.assertEqual(label['target'],'3c3d');self.assertAlmostEqual(label['value'],math.tanh(.2))
    def test_sac_board_options_roundtrip(self):
        from Experiments.config import configuration
        from Experiments.adapters import Adapter
        from Experiments.universal import make_core
        from Experiments.learning import learner,save_learner,load_learner
        cfg=configuration('Go',dict(network={'hidden_dim':8,'policy_hidden_dims':[8]},board={'size':5,'komi':.5}))
        original=learner(make_core(cfg['network']),Adapter('Go',cfg['board']),cfg)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'sac.pt';save_learner(original,path);loaded=load_learner(path)
        self.assertEqual(loaded.adapter.native.board_kwargs,cfg['board'])
        self.assertEqual(loaded.adapter.native.board().size,5)
    def test_baseline_completed_and_truncated_schedules(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('recovered_baseline_common',root/'Baseline_Model/experiment_common.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class Outcome:winner=True
        class ToyBoard:
            def __init__(self,seed=0):self.steps=0
            @property
            def turn(self):return self.steps%2==0
            @property
            def legal_moves(self):return [] if self.outcome() else ['advance']
            def outcome(self):return Outcome() if self.steps==2 else None
            def push(self,move):self.steps+=1
        class Agent:
            def select_move(self,board):return 'advance'
        with tempfile.TemporaryDirectory() as folder:
            complete=module.evaluate(Agent(),ToyBoard,Path(folder)/'complete',2,1,2)
            cut=module.evaluate(Agent(),ToyBoard,Path(folder)/'cut',2,1,1)
        self.assertEqual((complete['completed'],complete['wins'],complete['losses'],complete['score']),(2,1,1,.5))
        self.assertEqual((cut['completed'],cut['truncated'],cut['draws']),(0,2,0));self.assertIsNone(cut['score'])

if __name__=='__main__':unittest.main()
