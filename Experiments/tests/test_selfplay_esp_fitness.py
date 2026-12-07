"""Swiss pairing and fitness evidence for self-play ESP."""
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import torch

from Experiments.adapters import Adapter
from Experiments.learning import SACAdapter
from Experiments.selfplay_esp import run_game
from Experiments.swiss import SwissFitnessSettings, SwissPairing


class SwissFitnessTests(unittest.TestCase):
    def test_second_round_pairs_equal_scores_without_rematches(self):
        pairing = SwissPairing(population_size=8, rounds=2, seed=1729)
        first = pairing.next_round([0] * 8)
        points = [0] * 8
        for winner, _ in first:
            points[winner] = 2
        second = pairing.next_round(points)
        self.assertTrue(all(points[left] == points[right] for left, right in second))
        self.assertTrue({frozenset(pair) for pair in first}.isdisjoint(map(frozenset, second)))
        self.assertEqual(sorted(agent for pair in second for agent in pair), list(range(8)))

    def test_long_swiss_schedule_finishes_without_rematches(self):
        rng = random.Random(22)
        for size in (6, 10, 20):
            with self.subTest(size=size):
                pairing = SwissPairing(population_size=size, rounds=size - 1, seed=1729)
                all_pairs = set()
                for _ in range(size - 1):
                    points = [rng.randrange(10) for _ in range(size)]
                    round_pairs = pairing.next_round(points)
                    self.assertEqual(sorted(agent for pair in round_pairs for agent in pair), list(range(size)))
                    pairs = {frozenset(pair) for pair in round_pairs}
                    self.assertTrue(all_pairs.isdisjoint(pairs))
                    all_pairs.update(pairs)
                self.assertEqual(len(all_pairs), size * (size - 1) // 2)

    def test_rejects_unbalanced_bouts_and_invalid_points(self):
        for options in (dict(games_per_pair=3), dict(rounds=0), dict(draw_score=1.5),
                        dict(pairing_draw_score=float('nan')), dict(pair_attempts=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SwissFitnessSettings(**options)

    def test_two_generations_save_swiss_fitness_for_all_stages(self):
        overrides = dict(board={'size': 4},
                         network=dict(hidden_dim=8, policy_hidden_dims=[8]),
                         self_play=dict(max_plies=40, updates_per_round=1, batch_size=2,
                                        critic_warmup=0, min_actor_updates=1))
        options = dict(rounds=2, games_per_pair=4, opening_plies=1, max_plies=40,
                       seed=527, temperature=.7, draw_score=.25, pairing_draw_score=.5, pair_attempts=2)
        with TemporaryDirectory() as directory:
            result = run_game('Othello', overrides, output=Path(directory) / 'run', cycles=2,
                              swiss_fitness=options)
            output = Path(result['output'])
            log = json.loads(Path(result['train_log']).read_text(encoding='utf-8'))
            protocol = log['evaluation']
            self.assertEqual(protocol['system'], 'swiss')
            self.assertEqual({key: protocol[key] for key in options}, options)
            self.assertEqual(protocol['games_per_agent'], 8)
            self.assertEqual([g['generation'] for g in log['generations']], [1, 2])

            for generation in log['generations']:
                path = output / f"generation_{generation['generation']:02d}" / 'population.pt'
                payload = torch.load(path, weights_only=True, map_location='cpu')
                self.assertEqual(payload['protocol'], protocol)
                for training_round in payload['preparation']['self_play']:
                    for update in training_round['updates']:
                        replay_path = path.parent / update['replay']
                        buffer = SACAdapter(Adapter('Othello', {'size': 4}), 4096).create_buffer(1)
                        buffer.load(replay_path)
                        with gzip.open(replay_path, 'rt', encoding='utf-8') as stream:
                            saved_rows = json.load(stream)
                        self.assertEqual(list(buffer.rows), saved_rows)
                        self.assertEqual(len(saved_rows), update['replay_size'])
                        self.assertTrue(all(row['decision_seconds'] >= 0 for row in saved_rows))
                        complete = [row['game_timing'] for row in saved_rows if row['done']]
                        self.assertEqual(len(complete), training_round['games'])
                        for timing in complete:
                            seconds = timing['move_decision_seconds']
                            self.assertAlmostEqual(timing['mean_decision_seconds'], sum(seconds) / len(seconds))
                evidence = dict(before_sac=payload['preparation']['selection_games'],
                                after_sac=payload['preparation']['after_sac_games'],
                                after_averaging=payload['games'])
                self.assertEqual(set(evidence), set(generation['fitness']))
                first_round = None
                for phase, rows in generation['fitness'].items():
                    self.assertEqual(len(rows), 4)
                    self.assertEqual(len(evidence[phase]), 16)
                    round_one = [(g['player_1'], g['player_2']) for g in evidence[phase] if g['swiss_round'] == 1]
                    if first_round is None:
                        first_round = round_one
                    self.assertEqual(round_one, first_round)
                    for row in rows:
                        candidate = row['candidate']
                        observed = Counter()
                        opponents = []
                        for round_number in range(1, 3):
                            games = [game for game in evidence[phase] if game['swiss_round'] == round_number
                                     and candidate in (game['player_1'], game['player_2'])]
                            self.assertEqual(len(games), 4)
                            self.assertEqual(sum(game['player_1'] == candidate for game in games), 2)
                            opponents_this_round = {
                                game['player_2'] if game['player_1'] == candidate else game['player_1']
                                for game in games
                            }
                            self.assertEqual(len(opponents_this_round), 1)
                            opponents.append(opponents_this_round.pop())
                            for opening_number in range(2):
                                first, second = games[2 * opening_number:2 * opening_number + 2]
                                self.assertEqual(first['initial'], second['initial'])
                                self.assertEqual(first['seed'], second['seed'])
                                self.assertEqual(first['seed'], options['seed'] + (round_number - 1) * 2
                                                 + opening_number + first['discarded_pairs_before'] * 1_000_003)
                            for game in games:
                                self.assertTrue(game['finished'])
                                seat = game['player_1'] == candidate
                                reward = 0 if game['winner'] is None else 1 if game['winner'] == seat else -1
                                observed[reward] += 1
                        self.assertEqual(row['round_opponents'], opponents)
                        self.assertEqual(len(set(opponents)), 2)
                        self.assertEqual((row['wins'], row['draws'], row['losses']),
                                         (observed[1], observed[0], observed[-1]))
                        self.assertEqual(row['fitness'], (observed[1] + .25 * observed[0]) / 8)

                stages = generation['fitness']
                changed = {before['candidate'] for before, after in zip(stages['before_sac'], stages['after_sac'])
                           if before['state_hash'] != after['state_hash']}
                self.assertEqual(changed, set(generation['selected_for_sac']))
                self.assertEqual([row['state_hash'] for row in stages['after_averaging']],
                                 payload['population_hashes'])
                self.assertEqual(result['generations'][generation['generation'] - 1]['best_fitness'],
                                 generation['best_fitness']['after_averaging'])


if __name__ == '__main__':
    unittest.main()
