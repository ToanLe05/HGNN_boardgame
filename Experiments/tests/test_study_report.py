"""Verify the study exporter against saved evidence, including incomplete runs."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from Experiments.cross_game.artifacts import write_json
from Experiments.cross_game.protocol import stream_seed
from Experiments.cross_game.reporting import build_report, export_report


class StudyReportTests(unittest.TestCase):
    arm = "gnn.sac.transfer"
    seed = 17
    opponents = ("uniform", "uct", "source_archive")

    def panel(self, game, purpose, outcomes):
        rows = {}
        for name in self.opponents:
            counts = Counter(outcomes)
            rows[name] = {
                "wins": counts["W"], "draws": counts["D"], "losses": counts["L"], "capped": counts["C"],
                "score": (counts["W"] + .5 * (counts["D"] + counts["C"])) / len(outcomes),
                "games": [{"pair": 0, "seat": seat, "outcome": outcome, "opponent_seed":
                           stream_seed("final", game, self.seed, f"{purpose}_opponent_{name}", 0, seat)}
                          for seat, outcome in enumerate(outcomes, 1)],
            }
        return {"opponents": rows, "purpose": purpose, "split": "final", "pairs_per_opponent": 1,
                "count_caps": True, "score": rows["uniform"]["score"],
                "compute": {"moves": 100, "search_moves": 50, "actor_forwards": 60, "archive_actor_forwards": 15}}

    def fixture(self, root):
        plan = {"profile": "v1", "size": "final", "protocol_sha256": "frozen",
                "settings": {"target_steps": 100, "fractions": [0, .25, 1], "pairs_per_opponent": 1, "threshold": .8},
                "seeds": [self.seed], "phases": {
                    "p1": {target: {"fixed": [self.arm]} for target in ("hex11", "reversi6", "havannah5")},
                    "factorial": {"reversi6": {"fixed": [self.arm]}},
                },
                "game_variants": {
                    "hex11": {"family": "Hex", "tier": "same_family", "role": "final"},
                    "reversi6": {"family": "Reversi", "tier": "distant", "role": "final"},
                    "havannah5": {"family": "Havannah", "tier": "related", "role": "final"},
                }}
        write_json(root / "plan.json", plan)
        for game in ("hex11", "reversi6"):
            points = [{"step": step, "checkpoint": f"step_{step}.pt", "weights_sha256": str(step),
                       "evaluation": self.panel(game, "scoring", outcomes)}
                      for step, outcomes in ((0, "LC"), (25, "WL"), (100, "WD"))]
            result = {"target": game, "seed": self.seed, "arm": {"encoder": "gnn", "method": "sac",
                                                              "initialization": "transfer"},
                      "budget": 100, "milestones": points, "adaptation_seconds": 3, "scoring_seconds": 6,
                      "compute": {"moves": 80, "search_moves": 20, "replay_transitions_added": 40,
                                  "policy_evaluation_blocks": 2, "policy_evaluation_blocks_started": 3}}
            if game == "reversi6":
                result["telemetry_version"] = 1
                result["final_test"] = {key: points[-1][key] for key in ("step", "checkpoint", "weights_sha256")}
                result["final_test"].update(evaluation=self.panel(game, "heldout", "WC"), seconds=2)
            write_json(root / "runs" / game / str(self.seed) / self.arm / "results.json", result)

    def test_reexports_family_metrics_from_separate_test_schedule(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            json_path, markdown_path = export_report(root, root / "export")
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("Kết quả theo họ game", markdown_path.read_text(encoding="utf-8"))
            runs = {run["target"]: run for run in report["runs"]}
            holdout = runs["reversi6"]
            self.assertEqual(holdout["phases"], ["p1", "factorial"])
            self.assertEqual(holdout["zero_shot"]["win_rate_completed"], 0)
            self.assertEqual(holdout["zero_shot"]["score"], .25)
            self.assertAlmostEqual(holdout["learning_curve"]["auc"], 56.25)
            self.assertAlmostEqual(holdout["learning_curve"]["nauc"], .5625)
            self.assertEqual(holdout["interactions_to_threshold"]["right_censored_at"], 100)
            self.assertEqual(holdout["final_test"]["status"], "verified")
            self.assertEqual(holdout["final_test"]["metrics"]["win_rate_completed"], 1)
            self.assertEqual(holdout["final_test"]["metrics"]["capped"], 3)
            self.assertEqual(holdout["final_test"]["metrics"]["score"], .75)
            self.assertEqual(holdout["recorded_policy_evaluations_target"], 6)
            self.assertEqual(holdout["compute"]["adaptation"]["interactions"], 100)
            self.assertEqual(holdout["compute"]["adaptation"]["replay"]["added"], 40)
            self.assertEqual(holdout["compute"]["heldout_evaluation"]["interactions"], 150)
            self.assertEqual(holdout["compute"]["learning_curve_evaluation"]["wall_seconds"], 6)
            self.assertEqual(runs["hex11"]["final_test"]["status"], "missing")
            self.assertIsNone(runs["hex11"]["compute"]["adaptation"]["replay"]["added"])
            self.assertEqual(runs["havannah5"]["status"], "missing")
            self.assertIsNone(runs["havannah5"]["interactions_to_threshold"]["right_censored_at"])
            families = {family["family"]: family for family in report["cross_family_generalization"]}
            self.assertEqual(families["Reversi"]["scope"], "family_holdout")
            self.assertEqual(families["Hex"]["scope"], "same_family_final")
            self.assertEqual(families["Havannah"]["arms"][0]["scored_runs"], 0)
            self.assertIsNone(families["Hex"]["arms"][0]["mean_final_score"])

    def test_rejects_scores_reusing_curve_match_seeds(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            path = root / "runs" / "reversi6" / str(self.seed) / self.arm / "results.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            panel = result["final_test"]["evaluation"]
            panel["opponents"] = result["milestones"][-1]["evaluation"]["opponents"]
            write_json(path, result)
            report = build_report(root)
            final_test = next(run["final_test"] for run in report["runs"] if run["target"] == "reversi6")
            self.assertEqual(final_test["status"], "unverified_schedule")
            self.assertIsNone(final_test["metrics"])
