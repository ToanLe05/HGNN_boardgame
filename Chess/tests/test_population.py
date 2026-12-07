import copy
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid
import chess
import torch
from Chess.config import TrainingConfig, CHESS_ROOT as PROJECT_ROOT
from Chess.session import create_session
from Chess.population import (ModuleESP, PopulationEvaluator, tournament_schedule,
                                      fitness, state_hash, load_top_agent, weight_groups)


class PopulationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.path = PROJECT_ROOT / ('.population-test-'+uuid.uuid4().hex+'.pt')
        self.config = TrainingConfig(hidden_dim=8, subpopulation_size=2,
                                    collaboration_trials=2, evolution_top_k=2)
        self.session = create_session(self.config)

    def tearDown(self):
        self.path.unlink(missing_ok=True)
        self.path.with_suffix('.pt.tmp').unlink(missing_ok=True)

    def test_exact_100_all_opponents_and_colors(self):
        for size in (4, 10, 20):
            schedule = tournament_schedule(size, 100)
            self.assertEqual(len(schedule), size*50)
            for i in range(size):
                whites = Counter(b for a,b,_ in schedule if a==i)
                blacks = Counter(a for a,b,_ in schedule if b==i)
                self.assertEqual(sum(whites.values()), 50)
                self.assertEqual(whites, blacks)
                self.assertEqual(set(whites), set(range(size))-{i})
        with self.assertRaises(ValueError): tournament_schedule(20, 20)
        self.assertEqual(fitness(.25, .8, 40, 100), .5)
        self.assertEqual(fitness(0, 1, 0, 100), 0.)  # Draws are not half-wins.
        with self.assertRaises(ValueError): fitness(.5, float('nan'), 1, 100)

    def test_groups_cover_parameters_and_collaborators_are_balanced(self):
        search = ModuleESP(self.session)
        groups = weight_groups(self.session.agent)
        self.assertIn('hgnn1.linear.weight', groups['hgnn'])
        self.assertIn('skip.weight', groups['hgnn'])
        self.assertIn('policy_head.0', groups)
        self.assertIn('policy_head.2', groups)
        self.assertIn('value_head', groups)
        parameters = [p for names in groups.values() for p in names]
        self.assertEqual(len(parameters), len(set(parameters)))
        self.assertEqual(set(parameters), set(dict(self.session.agent.named_parameters())))
        teams, agents = search.assemble()
        for group in groups:
            self.assertEqual(Counter(t[group] for t in teams), {0:2, 1:2})
        for team,agent in zip(teams,agents):
            for group,index in team.items():
                for key,value in search.subpopulations[group][index].items():
                    self.assertTrue(torch.equal(value, agent.state_dict()[key]))

    def evaluator(self):
        return PopulationEvaluator(self.config, PROJECT_ROOT/'baseline_small/dataset.json')

    @staticmethod
    def fake_game(*args, **kwargs):
        board = chess.Board()
        moves = ['f2f3','e7e5','g2g4','d8h4']
        for uci in moves: board.push_uci(uci)
        return dict(opening='',color='white',moves=moves,final_fen=board.fen(),
                    score=0.,result='0-1',termination='CHECKMATE',plies=4,total_plies=4), []

    def test_evaluation_credit_top_k_restore_and_atomic_failure(self):
        search = ModuleESP(self.session, seed=81)
        evaluator = self.evaluator()
        def accuracy(agent, puzzles):
            # Only the game runner is stubbed: scheduling/scoring/archive run unchanged.
            return dict(puzzle_accuracy=.5,puzzles=2,solved=1,position_accuracy=.5)
        with patch('Chess.population.play', side_effect=self.fake_game), \
             patch('Chess.population.puzzle_accuracy', side_effect=accuracy):
            payload = search.generation_step(evaluator, self.path)
        self.assertEqual(len(payload['games']), 200)
        self.assertEqual(len(payload['top_agents']), 2)
        for record in payload['records']:
            self.assertEqual(record['games'], 100)
            self.assertEqual(record['wins'], 50)
            self.assertEqual(record['fitness'], .5)
        for group, scores in payload['credits'].items(): self.assertEqual(scores, [.5,.5])
        top = load_top_agent(self.path)
        self.assertEqual(state_hash(top.agent.state_dict()), payload['top_agents'][0]['state_hash'])
        resumed = ModuleESP.load(self.path)
        expected_teams, expected_agents = search.assemble()
        actual_teams, actual_agents = resumed.assemble()
        self.assertEqual(expected_teams, actual_teams)
        self.assertEqual([state_hash(a.state_dict()) for a in expected_agents],
                         [state_hash(a.state_dict()) for a in actual_agents])
        old_bytes = self.path.read_bytes()
        before = copy.deepcopy(search.rng.getstate())
        with patch.object(evaluator, 'evaluate', return_value=([], [])), self.assertRaises(ValueError):
            search.generation_step(evaluator, self.path)
        self.assertEqual(before, search.rng.getstate())
        self.assertEqual(old_bytes, self.path.read_bytes())

    def test_default_top_ten_sorted_and_burst_preserves_architecture(self):
        config = TrainingConfig(hidden_dim=8, evolution_burst_patience=1)
        search = ModuleESP(create_session(config))
        evaluator = PopulationEvaluator(config, PROJECT_ROOT/'baseline_small/dataset.json')
        scores = [dict(puzzle_accuracy=i/20,puzzles=20,solved=i,position_accuracy=i/20)
                  for i in range(20)]
        search.best_score = 1.  # Force the documented fixed-architecture burst branch.
        template_hash = state_hash(search.template.state_dict())
        with patch('Chess.population.play', side_effect=self.fake_game), \
             patch('Chess.population.puzzle_accuracy', side_effect=scores), \
             patch('builtins.print'):
            result = search.generation_step(evaluator, self.path)
        self.assertTrue(result['burst'])
        self.assertEqual([r['candidate'] for r in result['top_agents']], list(range(19,9,-1)))
        self.assertEqual(len(result['top_agents']), 10)
        self.assertEqual(template_hash, state_hash(search.template.state_dict()))
        for group, members in search.subpopulations.items():
            for member in members:
                self.assertEqual(set(member), set(search.groups[group]))


if __name__ == '__main__': unittest.main()
