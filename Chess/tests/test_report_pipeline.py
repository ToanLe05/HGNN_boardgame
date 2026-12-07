import copy
from contextlib import contextmanager
import uuid
import json
import subprocess
import sys
from dataclasses import asdict
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from Chess.config import TrainingConfig, CHESS_ROOT as PROJECT_ROOT
from Chess.session import create_session
from Chess.population import ModuleESP, PopulationEvaluator, state_hash
from Chess.report_pipeline import load_splits, train_puzzles, ReportExperiment, write_json
import test_population


@contextmanager
def test_folder():
    # tempfile's 0700 directory mode creates inaccessible ACLs in this Windows
    # sandbox. Ordinary workspace directories inherit the working project ACL.
    path = PROJECT_ROOT / ('.report-test-'+uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        for file in path.iterdir():
            file.unlink()
        path.rmdir()


class ReportPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = TrainingConfig(hidden_dim=8,subpopulation_size=2,
            collaboration_trials=2,evolution_top_k=2,fitness_self_play_games=6)

    def test_preparation_inherits_each_module_and_evaluates_reassembled_weights(self):
        search = ModuleESP(create_session(self.config),self.config,seed=8)
        evaluator = PopulationEvaluator(self.config,PROJECT_ROOT/'baseline_small/dataset.json')
        captured = {}
        def prepare(agents,teams):
            trained = []
            for i,agent in enumerate(agents):
                with torch.no_grad():
                    for p in agent.parameters(): p.add_(float(i+1))
                trained.append(copy.deepcopy(agent.state_dict()))
            captured.update(teams=teams,trained=trained)
            return {'trained':len(agents)}
        original_evaluate = evaluator.evaluate
        def evaluate(agents):
            captured['evaluated'] = [copy.deepcopy(a.state_dict()) for a in agents]
            return original_evaluate(agents)
        with test_folder() as folder:
            path = Path(folder)/'population.pt'
            with patch.object(evaluator,'evaluate',side_effect=evaluate), \
                 patch('Chess.population.play',side_effect=test_population.PopulationTests.fake_game):
                result = search.generation_step(evaluator,path,prepare=prepare)
            for i,team in enumerate(captured['teams']):
                for group,index in team.items():
                    collaborators = [s for s,t in zip(captured['trained'],captured['teams']) if t[group]==index]
                    for name in search.groups[group]:
                        expected = torch.stack([s[name] for s in collaborators]).mean(0)
                        self.assertTrue(torch.equal(captured['evaluated'][i][name],expected))
                self.assertEqual(state_hash(captured['evaluated'][i]),result['population_hashes'][i])
            self.assertEqual(result['preparation'],{'trained':4})
            old_bytes = path.read_bytes()
            old_rng = search.rng.getstate()
            def fail(agents,teams):
                with torch.no_grad(): next(agents[0].parameters()).add_(999)
                raise ValueError('Training failed')
            with self.assertRaisesRegex(ValueError,'Training failed'):
                search.generation_step(evaluator,path,prepare=fail)
            self.assertEqual(path.read_bytes(),old_bytes)
            self.assertEqual(search.rng.getstate(),old_rng)

    def test_disjoint_splits_and_puzzle_training_does_not_encode_test(self):
        rows,groups,cached = load_splits(PROJECT_ROOT/'baseline_small/dataset.json')
        self.assertEqual(set(cached),{'train','validation'})
        self.assertEqual([sum(r['split']==s for r in rows) for s in
                          ['train','validation','test']],[175,36,34])
        self.assertFalse(groups['train'] & groups['validation'])
        self.assertFalse(groups['train'] & groups['test'])
        agent = create_session(self.config).agent
        record = train_puzzles(agent,cached['train'][:8],cached['validation'][:4],self.config,2,17)
        self.assertLessEqual(record['after']['cross_entropy'],record['before']['cross_entropy'])
        self.assertIn(record['best_epoch'],[0,1,2])

    def test_test_locked_until_all_cycles_and_output_protected(self):
        with test_folder() as folder:
            experiment = ReportExperiment(PROJECT_ROOT.parent/'agent_config.json',folder,cycles=3,workers=1)
            self.assertEqual(experiment.protocol['population_size'],20)
            self.assertEqual(experiment.protocol['retained'],10)
            self.assertEqual(experiment.config.fitness_self_play_games,100)
            with self.assertRaisesRegex(ValueError,'locked'):
                experiment.final_test()
            with self.assertRaises(FileExistsError):
                ReportExperiment(PROJECT_ROOT.parent/'agent_config.json',folder)

    def test_file_worker_process_transports_models_and_game_evidence(self):
        with test_folder() as folder:
            source,destination,log = folder/'input.pt',folder/'output.json',folder/'worker.log'
            session = create_session(self.config)
            # Terminal opening isolates process/model/result transport. This is
            # an IPC test, not a substitute for the real 100-game tournament.
            torch.save(dict(states=[session.agent.state_dict()]*2,
                network=session.agent.network_config,configuration=asdict(self.config),
                tasks=[(0,1,0,'f2f3 e7e5 g2g4 d8h4')]),source)
            with log.open('w',encoding='utf-8') as stream:
                subprocess.run([sys.executable,'-m','Chess.report_pipeline',
                    '--fitness-worker',str(source),str(destination),'0','1'],
                    cwd=PROJECT_ROOT.parent,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=60)
            rows = json.loads(destination.read_text(encoding='utf-8'))
            self.assertEqual(rows[0]['position'],0)
            self.assertEqual(rows[0]['result'][2]['termination'],'CHECKMATE')
            self.assertEqual(rows[0]['result'][2]['score'],0.)

    def test_boundary_resume_restores_next_teams_and_keeps_test_locked(self):
        with test_folder() as folder:
            config_path = folder/'config.json'
            settings = dict(hidden_dim=8,subpopulation_size=2,collaboration_trials=2,
                            evolution_top_k=2,fitness_self_play_games=6)
            write_json(config_path,settings)
            experiment = ReportExperiment(config_path,folder,cycles=3,workers=1)
            with patch('Chess.population.play',side_effect=test_population.PopulationTests.fake_game):
                experiment.search.generation_step(experiment.evaluator,folder/'population.pt')
            write_json(folder/'cycles.json',[dict(cycle=1)])
            resumed = ReportExperiment.resume(folder,workers=1)
            self.assertEqual(len(resumed.summaries),1)
            self.assertEqual(resumed.search.generation,1)
            expected_teams,expected_agents = experiment.search.assemble()
            actual_teams,actual_agents = resumed.search.assemble()
            self.assertEqual(expected_teams,actual_teams)
            self.assertEqual([state_hash(a.state_dict()) for a in expected_agents],
                             [state_hash(a.state_dict()) for a in actual_agents])
            with self.assertRaisesRegex(ValueError,'locked'):
                resumed.final_test()


if __name__=='__main__': unittest.main()
