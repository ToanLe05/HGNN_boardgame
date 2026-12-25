import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from Baseline_Model.FixedOpponents import arena
from Baseline_Model.Paper_Architectures.reproduction_scores import WinScores, game_summary, normalized_auc


class PaperWinScoreTests(unittest.TestCase):
    def test_auc_over_common_action_interval(self):
        self.assertAlmostEqual(normalized_auc([0, 5, 10], [0, .5, 1], start=3, stop=8), .55)
        self.assertIsNone(normalized_auc([0, 5, 10], [0, None, 1]))
        self.assertIsNone(normalized_auc([0, 5, 5], [0, .5, 1]))
        self.assertIsNone(normalized_auc([None], [.5]))

    def test_arena_counts_only_post_opening_actions_by_seat(self):
        profile = {"board": {"size": 3, "swap": False}, "opening_plies": 2, "max_plies": 5}
        first = {"id": "candidate", "adapter": "random"}
        second = {"id": "Random", "adapter": "random"}
        opening = arena.opening_for("Hex", profile, 42)
        row = arena.play("Hex", profile, first, second, opening, 42)
        self.assertEqual(row["plies"], len(opening) + sum(row["seat_plies"]))
        self.assertEqual(row["seat_plies"], [2, 1])

    def test_caps_do_not_become_draws_or_curve_points(self):
        run = SimpleNamespace(
            data={"model": "test", "environment_mode": "project", "preset": "smoke", "seed": 1},
            args=SimpleNamespace(win_score=True, seed=1),
        )
        base = {"first": "candidate", "second": "Random", "candidate_seat": 1,
                "opponent": "Random", "opening": ["a"], "plies": 4, "seat_plies": [2, 1], "seed": 1}
        completed = dict(base, status="completed", winner=None)
        capped = dict(base, status="truncated", winner=None)
        score = game_summary([completed, capped], seed=1)
        self.assertEqual(score["draws"], 1)
        self.assertEqual(score["truncated"], 1)
        self.assertIsNone(score["score"])
        self.assertEqual(score["completed_score"], .5)
        self.assertEqual(score["evaluation_candidate_moves"], 4)

        with TemporaryDirectory() as tmp:
            run.output = Path(tmp)
            scores = WinScores(run)
            for progress, steps, games in ((0, 0, [completed]), (1, 13, [completed, capped])):
                scores.from_games("phase", "Hex", {"size": 7}, games=games, progress=progress,
                                  steps=steps, checkpoint="weights.pt", protocol={"opponent": "Random"})
            scores.finish("completed")
            report = json.loads((run.output / "win_score.json").read_text(encoding="utf-8"))
            self.assertIsNone(report["curves"]["phase"]["Random"]["nAUC_actions"])
            self.assertEqual(report["curves"]["phase"]["Random"]["last_action"], 13)
            with (run.output / "win_score.csv").open(encoding="utf-8", newline="") as source:
                first, last = list(csv.DictReader(source))
            self.assertEqual(first["score"], "0.5")
            self.assertEqual(last["score"], "")
            self.assertEqual(last["environment_steps"], "13")


if __name__ == "__main__":
    unittest.main()
