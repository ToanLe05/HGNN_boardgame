"""Regression checks for the study controls and budgeted learning path."""

import unittest
from collections import Counter
from dataclasses import replace

import torch

from Experiments.cross_game.encoding import Candidate, Event, GLOBAL_WIDTH, NODE_WIDTH, Observation, VOCAB, masked
from Experiments.cross_game.learning import distribution, signed_bootstrap
from Experiments.cross_game.metrics import contrast_terms, curve, interval
from Experiments.cross_game.model import new_actor, pack
from Experiments.cross_game.play import BudgetExhausted, Meter
from Experiments.cross_game.protocol import Arm, arms_for, stream_seed
from Experiments.cross_game.relations import Group, lines_in_grid


class CrossGameTests(unittest.TestCase):
    def test_candidate_scores_and_batching_preserve_observation(self):
        features = tuple(k == "add" for k in VOCAB) + tuple(masked((None, None))) + (1., 0.)
        events = lambda target: (Event("add", -1, target, features),)
        a = Candidate("a", -1, 0, (0,), events(0), 0, False)
        b = Candidate("b", -1, 2, (2,), events(2), 0, False)
        obs = Observation(torch.rand(3, NODE_WIDTH), torch.rand(GLOBAL_WIDTH),
                          (Group("line", ((0, 0), (1, 0), (2, 0))),), (), (a, b))
        for arch in ("gnn", "hgnn"):
            with self.subTest(arch=arch):
                actor = new_actor(arch, 589, width=16)
                alone = actor.score(obs)
                batch = pack([obs, replace(obs, candidates=(b, a))], arch)
                both = actor(batch)
                torch.testing.assert_close(both[:2], alone, rtol=0, atol=1e-5)
                torch.testing.assert_close(both[2:].flip(0), alone, rtol=0, atol=1e-5)
                p, _ = distribution(both, batch)
                torch.testing.assert_close(p.reshape(2, 2).sum(1), torch.ones(2))

    def test_interaction_meter_charges_simulated_and_applied_decisions(self):
        class Position:
            def __init__(self):
                self.moves = []

            def apply(self, move):
                self.moves.append(move)

        position = Position()
        meter = Meter(2)
        meter.apply(position, "a", simulated=True)
        meter.apply(position, "b")
        self.assertEqual(meter.spent, 2)
        self.assertEqual(meter.counts, Counter({"moves": 1, "search_moves": 1,
                                                "play.moves": 1, "play.search_moves": 1}))
        with self.assertRaises(BudgetExhausted):
            meter.apply(position, "c")
        self.assertEqual(position.moves, ["a", "b"])

    def test_signed_value_across_decisions_of_same_or_opposite_agent(self):
        reward = torch.zeros(3)
        sign = torch.tensor([1, -1, 0])
        torch.testing.assert_close(signed_bootstrap(reward, sign, torch.ones(3), .5),
                                   torch.tensor([.5, -.5, 0.]))

    def test_rq3_table_has_scratch_controls_and_distinct_estimator(self):
        arms = arms_for("table", "p3", "qubic_standard76")
        self.assertEqual(len(arms), 6)
        terms = contrast_terms("table", "p3", "qubic_standard76", None)["esp_minus_global"]
        self.assertEqual(terms, {Arm("hgnn", "sac_esp", "transfer"): 1, Arm("hgnn", "sac_esp", "scratch"): -1,
                                 Arm("hgnn", "sac_global", "transfer"): -1, Arm("hgnn", "sac_global", "scratch"): 1})
        v1 = arms_for("v1", "p3", "y7", "gnn")
        self.assertTrue(all(a.initialization == "transfer" for a in v1))

    def test_metrics_censor_without_extrapolation(self):
        points = [{"step": b, "evaluation": {"score": p}} for b, p in [(0, .2), (20, .4), (100, .5)]]
        report = curve(points, .55)
        self.assertAlmostEqual(report["nauc"], .42)
        self.assertAlmostEqual(report["auc"], 42)
        self.assertEqual(report["right_censored_at"], 100)
        self.assertEqual(report["threshold_status"], "right_censored")
        self.assertIsNone(report["steps_to_threshold"])
        self.assertIsNone(interval([.1], 100)["ci95"])

    def test_incomplete_curve_does_not_censor_or_extrapolate(self):
        points = [{"step": 0, "evaluation": {"score": .2}}, {"step": 100, "evaluation": {"score": .4}}]
        report = curve(points, .55, budget=100, expected_steps=(0, 25, 100))
        self.assertEqual(report["missing_scores"], 1)
        self.assertEqual(report["threshold_status"], "incomplete")
        self.assertIsNone(report["nauc"])
        self.assertIsNone(report["right_censored_at"])
        zero = curve(points, .2, budget=100, expected_steps=(0, 25, 100))
        self.assertEqual(zero["steps_to_threshold"], 0)
        self.assertEqual(zero["threshold_status"], "reached")
        with self.assertRaises(ValueError):
            curve(list(reversed(points)), .55, budget=100)

    def test_3d_structured_lines_and_seeds(self):
        grid = {(x, y, z): x + y * 4 + z * 16 for x in range(4) for y in range(4) for z in range(4)}
        self.assertEqual(len(lines_in_grid(grid, 4)), 76)
        self.assertEqual(len(lines_in_grid(grid, 4, planar=True)), 40)
        a = stream_seed("development", "hex9", 11, "scoring")
        self.assertEqual(a, stream_seed("development", "hex9", 11, "scoring"))
        self.assertNotEqual(a, stream_seed("final", "hex9", 11, "scoring"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
