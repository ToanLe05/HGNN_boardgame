"""Export study metrics from saved JSON, without loading models or game engines."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import json

from .artifacts import atomic_output, write_json
from .metrics import curve, panel_outcomes
from .protocol import Arm, stream_seed


def _read(path, default=None):
    if default is not None and not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _jobs(plan, selection):
    jobs = defaultdict(list)
    unresolved = []
    for phase, games in plan["phases"].items():
        for target, alternatives in games.items():
            if len(alternatives) == 1:
                arms = next(iter(alternatives.values()))
            elif selection in alternatives:
                arms = alternatives[selection]
            else:
                unresolved.append({"phase": phase, "game": target})
                continue
            for seed in plan["seeds"]:
                for arm in arms:
                    jobs[target, seed, arm].append(phase)
    return jobs, unresolved


def _performance(panel):
    opponents = panel["opponents"]
    return {"score": panel["score"], **panel_outcomes(opponents),
            "opponents": {name: {key: row.get(key) for key in (
                "wins", "draws", "losses", "capped", "cap_fraction", "win_rate_completed", "score")}
                for name, row in opponents.items()}}


def _work(counts, seconds, *, instrumented=False):
    if counts is None:
        return None
    return {
        "wall_seconds": seconds,
        "moves": counts.get("moves", 0),
        "search_moves": counts.get("search_moves", 0),
        "interactions": counts.get("moves", 0) + counts.get("search_moves", 0),
        "opening_moves": counts.get("opening_moves", 0),
        "actor_forwards": counts.get("actor_forwards", 0),
        "archive_actor_forwards": counts.get("archive_actor_forwards", 0) if instrumented else None,
        "actor_forwards_training": counts.get("actor_forwards_training", 0),
        "critic_forwards": counts.get("critic_forwards", 0),
        "search_rollouts": counts.get("search_rollouts", 0),
        "gradient_updates": counts.get("gradient_updates", 0),
        "policy_evaluations": {
            "fitness_blocks_started": counts.get("policy_evaluation_blocks_started", 0) if instrumented else None,
            "fitness_blocks_completed": counts.get("policy_evaluation_blocks", 0),
            "fitness_population_stages_started": counts.get("fitness_population_stages_started", 0)
            if instrumented else None,
            "fitness_population_stages_completed": counts.get("fitness_population_stages_completed", 0)
            if instrumented else None,
            "fitness_matches_started": counts.get("fitness_matches_started", 0) if instrumented else None,
            "fitness_matches_finished": counts.get("fitness_matches_finished", 0) if instrumented else None,
        },
        "replay": {key: counts.get(f"replay_transitions_{key}", 0) if instrumented else None
                   for key in ("added", "evicted", "sampled", "discarded")},
        "counters": counts,
    }


def _panel_work(panels, seconds, *, instrumented):
    if not panels:
        return None
    counts = Counter()
    matches = 0
    for panel in panels:
        counts.update(panel["compute"])
        matches += panel_outcomes(panel["opponents"])["matches"]
    work = _work(dict(counts), seconds, instrumented=instrumented)
    work["policy_evaluations"].update(checkpoint_panels=len(panels), panel_matches=matches)
    return work


def _schedule(panel, target, seed, split, purpose, pairs, names, count_caps):
    if (panel.get("purpose") != purpose or panel.get("split") != split
            or panel.get("count_caps") is not count_caps or panel.get("pairs_per_opponent") != pairs
            or set(panel["opponents"]) != set(names)):
        return False
    for opponent in names:
        row = panel["opponents"][opponent]
        games = row["games"]
        expected = {(i, seat, stream_seed(split, target, seed, f"{purpose}_opponent_{opponent}", i, seat))
                    for i in range(pairs) for seat in (1, 2)}
        recorded = {(game["pair"], game["seat"], game["opponent_seed"]) for game in games}
        counts = Counter(game["outcome"] for game in games)
        if len(games) != len(expected) or recorded != expected or set(counts) - set("WDLC") or any(
                row[key] != counts[outcome]
                for key, outcome in zip(("wins", "draws", "losses", "capped"), "WDLC", strict=True)):
            return False
    return True


def _final_test(saved, point, target, seed, plan):
    if not saved:
        return {"status": "missing", "metrics": None}
    keys = ("step", "checkpoint", "weights_sha256")
    if (not point or not point.get("checkpoint") or not point.get("weights_sha256")
            or any(saved.get(key) != point[key] for key in keys)):
        return {"status": "checkpoint_mismatch", "metrics": None}
    evaluation = saved["evaluation"]
    size = plan["size"]
    split = {"smoke": "engineering", "pilot": "development", "final": "final"}[size]
    names = ("uniform", "uct", "source_archive") if size == "final" else ("uniform", "greedy", "uct")
    pairs = plan["settings"]["pairs_per_opponent"]
    count_caps = plan["profile"] == "v1"
    curve_panel = point.get("evaluation") or {}
    if not (_schedule(curve_panel, target, seed, split, "scoring", pairs, names, count_caps)
            and _schedule(evaluation, target, seed, split, "heldout", pairs, names, count_caps)):
        return {"status": "unverified_schedule", "metrics": None}
    curve_seeds = {game["opponent_seed"] for row in curve_panel["opponents"].values() for game in row["games"]}
    test_seeds = {game["opponent_seed"] for row in evaluation["opponents"].values() for game in row["games"]}
    if curve_seeds & test_seeds:
        return {"status": "overlapping_matches", "metrics": None}
    return {"status": "verified", "metrics": _performance(evaluation), **{key: saved[key] for key in keys}}


def _curve_observations(data, planned):
    points = []
    for step in planned:
        panel = data.get(step, {}).get("evaluation")
        outcomes = panel_outcomes(panel["opponents"]) if panel else {"win_rate_completed": None}
        points.append({"interactions": step, "score": panel["score"] if panel else None, **outcomes})
    return points


def _run(root, plan, target, seed, arm, phases):
    folder = (root / "runs" / target / str(seed) / arm).resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"Run path is outside the experiment directory: {folder}")
    results = folder / "results.json"
    artifact = results if results.is_file() else folder / "adaptation.json"
    saved = _read(artifact, {})
    budget = plan["settings"]["target_steps"]
    if saved and (saved["target"], saved["seed"], Arm(**saved["arm"]).key, saved["budget"]) != (
            target, seed, arm, budget):
        raise ValueError(f"Run identity or budget differs from plan.json: {artifact}")
    planned = sorted({int(budget * fraction) for fraction in plan["settings"]["fractions"]})
    points = saved.get("milestones", [])
    data = {point["step"]: point for point in points}
    threshold = plan["settings"]["threshold"]
    stats = curve(points, threshold, budget=budget, expected_steps=planned)
    instrumented = saved.get("telemetry_version") == 1
    final = saved.get("final_test")
    scores = [point["evaluation"] for point in points if point.get("evaluation")]
    adaptation_seconds = saved.get("adaptation_seconds")
    if adaptation_seconds is None and budget in data:
        adaptation_seconds = data[budget].get("adaptation_elapsed_seconds")
    source = saved.get("source") or {}
    zero = data.get(0, {}).get("evaluation")
    variant = plan["game_variants"][target]
    compute = {
        "adaptation": _work(saved.get("compute"), adaptation_seconds, instrumented=instrumented),
        "learning_curve_evaluation": _panel_work(scores, saved.get("scoring_seconds"), instrumented=instrumented),
        "heldout_evaluation": (_panel_work([final["evaluation"]], final.get("seconds"),
                                           instrumented=instrumented) if final else None),
    }
    completed_evaluations = sum(
        work["policy_evaluations"]["fitness_blocks_completed"] + work["policy_evaluations"].get("checkpoint_panels", 0)
        for work in compute.values() if work is not None)
    return {
        "target": target, "family": variant["family"], "tier": variant["tier"], "role": variant["role"],
        "seed": seed, "arm": arm, "phases": phases, "budget": budget,
        "status": "scored" if results.is_file() else "adapted" if saved else "missing",
        "artifact": artifact.relative_to(root).as_posix() if saved else None,
        "source_checkpoint": source.get("checkpoint"), "source_games": source.get("games", []),
        "zero_shot": _performance(zero) if zero else None,
        "learning_curve": {
            "auc": stats["auc"], "nauc": stats["nauc"], "missing_scores": stats["missing_scores"],
            "budget_end_curve_score": stats["final_score"],
            "points": _curve_observations(data, planned),
        },
        "interactions_to_threshold": {
            "threshold": threshold, "status": stats["threshold_status"], "first_observed": stats["steps_to_threshold"],
            "right_censored_at": stats["right_censored_at"],
        },
        "final_test": _final_test(final, data.get(budget), target, seed, plan),
        "recorded_policy_evaluations_target": completed_evaluations if saved else None,
        "compute": compute,
    }


def _mean(values):
    return fmean(values) if values and None not in values else None


def _families(runs, size):
    groups = defaultdict(list)
    for run in runs:
        groups[run["family"], run["tier"], run["role"]].append(run)
    families = []
    for (family, tier, role), group in sorted(groups.items()):
        scope = {"smoke": "engineering", "pilot": "development", "final": "final"}[size]
        if scope == "final" and role == "final":
            scope = "same_family_final" if tier == "same_family" else "family_holdout"
        arms = defaultdict(list)
        for run in group:
            arms[run["arm"]].append(run)
        summaries = []
        for arm, rows in sorted(arms.items()):
            games = defaultdict(list)
            for run in rows:
                games[run["target"]].append(run)
            arm_summary = {"arm": arm, "planned_runs": len(rows), "scored_runs": sum(
                run["status"] == "scored" for run in rows), "verified_final_panels": sum(
                run["final_test"]["status"] == "verified" for run in rows)}
            for name, scores in (
                ("mean_zero_shot_win_rate", lambda run: (run["zero_shot"] or {}).get("win_rate_completed")),
                ("mean_nauc", lambda run: run["learning_curve"]["nauc"]),
                ("mean_final_win_rate", lambda run: (run["final_test"]["metrics"] or {}).get("win_rate_completed")),
                ("mean_final_score", lambda run: (run["final_test"]["metrics"] or {}).get("score")),
            ):
                arm_summary[name] = _mean([_mean([scores(run) for run in by_seed]) for by_seed in games.values()])
            summaries.append(arm_summary)
        families.append({"family": family, "tier": tier, "scope": scope,
                         "games": sorted({run["target"] for run in group}), "arms": summaries})
    return families


def build_report(run_dir):
    root = Path(run_dir).resolve()
    plan = _read(root / "plan.json")
    summary = _read(root / "summary.json", {})
    if summary and any(plan[key] != summary[key] for key in ("profile", "size", "protocol_sha256", "settings")):
        raise ValueError("plan.json and summary.json describe different experiment configurations")
    selection = (summary.get("p2_selection") or plan.get("validation") or {}).get("chosen")
    jobs, unresolved = _jobs(plan, selection)
    runs = [_run(root, plan, target, seed, arm, phases) for (target, seed, arm), phases in sorted(jobs.items())]
    sources = []
    for source in _read(root / "sources.json", []):
        instrumented = source.get("telemetry_version") == 1
        per_game = {game: _work(counts, None, instrumented=instrumented)
                    for game, counts in source["compute_by_game"].items()}
        sources.append({"checkpoint": source["checkpoint"], "archive": source["archive"],
                        "method": source["method"], "weights_sha256": source["weights_sha256"],
                        "wall_seconds": source["seconds"], "compute_by_game": per_game})
    return {
        "schema_version": 1, "run_directory": str(root), "profile": plan["profile"], "size": plan["size"],
        "protocol_sha256": plan["protocol_sha256"], "implementation_sha256": plan.get("implementation_sha256"),
        "hardware": summary.get("hardware"), "system": plan.get("system"),
        "execution_wall_seconds": summary.get("execution_seconds"), "source_game_families": plan.get("source_game_families"),
        "sources": sources, "unresolved_phase_plans": unresolved, "runs": runs,
        "cross_family_generalization": _families(runs, plan["size"]),
    }


def _number(value):
    if value is None:
        return "—"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _table(lines, columns, rows):
    lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(_number(value).replace("|", r"\|") for value in row) + " |")
    lines.append("")


def _performance_rows(report):
    for run in report["runs"]:
        zero = run["zero_shot"] or {}
        final = run["final_test"]["metrics"] or {}
        hit = run["interactions_to_threshold"]
        at = hit["first_observed"] if hit["status"] == "reached" else hit["right_censored_at"]
        yield (run["family"], run["target"], run["seed"], run["arm"], zero.get("win_rate_completed"),
               run["learning_curve"]["auc"], run["learning_curve"]["nauc"], final.get("win_rate_completed"),
               final.get("score"), run["final_test"]["status"], hit["threshold"], hit["status"], at,
               run["recorded_policy_evaluations_target"])


def _compute_rows(report):
    for run in report["runs"]:
        for stage, work in run["compute"].items():
            if work is None:
                continue
            policy = work["policy_evaluations"]
            yield (run["target"], run["seed"], run["arm"], stage, work["wall_seconds"], work["moves"],
                   work["search_moves"], policy["fitness_blocks_started"], policy["fitness_blocks_completed"],
                   policy.get("checkpoint_panels"), policy.get("panel_matches"), work["actor_forwards"],
                   work["gradient_updates"])


def render_markdown(report):
    lines = ["# Báo cáo thí nghiệm chuyển giao", "",
             f"Profile **{report['profile']}**, quy mô **{report['size']}**",
             f"Thời gian toàn lượt chạy **{_number(report['execution_wall_seconds'])} giây**", ""]
    if hardware := report["hardware"]:
        processor = hardware.get("gpu") or hardware.get("cpu")
        lines.extend([f"Thiết bị **{hardware.get('device')}** · {processor} · {hardware.get('threads')} luồng", ""])
    if report["size"] != "final":
        lines.extend(["Số liệu thuộc lượt kỹ thuật hoặc tập phát triển.", ""])
    if report["unresolved_phase_plans"]:
        lines.extend(["Một số nhánh đang chờ kết quả chọn biểu diễn P2.", ""])
    lines.extend([
        "Tỷ lệ thắng dùng các ván kết thúc theo luật. Điểm dùng quy tắc chấm của profile. "
        "AUC dùng score qua các mốc ngân sách, nAUC bằng AUC chia cho K. "
        "Ngưỡng được ghi ở mốc đầu tiên quan sát thấy đạt. "
        "Dấu — biểu thị giá trị chưa có hoặc chưa đủ dữ liệu.", "",
        "## Zero-shot, đường cong học và test cuối", "",
    ])
    _table(lines, ("Họ game", "Game", "Seed", "Nhánh", "Win 0", "AUC", "nAUC", "Win test K", "Score test K",
                   "Test cuối", "Ngưỡng", "Trạng thái ngưỡng", "Mốc tương tác", "Lượt chấm policy"),
           _performance_rows(report))
    lines.extend(["## Kết quả theo họ game", ""])
    _table(lines, ("Họ game", "Tầng", "Phạm vi", "Nhánh", "Run theo kế hoạch", "Run đã chấm", "Panel cuối hợp lệ",
                   "Win 0", "nAUC", "Win test K", "Score test K"),
           ((group["family"], group["tier"], group["scope"], row["arm"], row["planned_runs"], row["scored_runs"],
             row["verified_final_panels"], row["mean_zero_shot_win_rate"], row["mean_nauc"], row["mean_final_win_rate"],
             row["mean_final_score"]) for group in report["cross_family_generalization"] for row in group["arms"]))
    lines.extend(["## Policy evaluations và chi phí tính toán", "",
                  "Block fitness là một lượt chấm ứng viên EA/ESP. Panel là một lượt chấm checkpoint. "
                  "Cột lượt chấm policy cộng block hoàn tất và panel đã ghi trên game đích. "
                  "Mỗi panel gồm các ván với nhiều đối thủ. Thời gian tính theo giây.", ""])
    _table(lines, ("Game", "Seed", "Nhánh", "Giai đoạn", "Giây", "Nước thật", "Bước tìm kiếm", "Block đã bắt đầu",
                   "Block hoàn tất", "Panel", "Ván trong panel", "Actor forwards", "Gradient updates"),
           _compute_rows(report))
    if report["sources"]:
        lines.extend(["### Chi phí huấn luyện nguồn", ""])
        _table(lines, ("Checkpoint", "Phương pháp", "Giây", "Nước thật", "Bước tìm kiếm", "Block fitness hoàn tất"),
               ((source["checkpoint"], source["method"], source["wall_seconds"],
                 sum(work["moves"] for work in source["compute_by_game"].values()),
                 sum(work["search_moves"] for work in source["compute_by_game"].values()),
                 sum(work["policy_evaluations"]["fitness_blocks_completed"]
                     for work in source["compute_by_game"].values())) for source in report["sources"]))
    lines.extend(["Chi tiết từng mốc, W/D/L/C, cấu hình thiết bị và bộ đếm replay nằm trong "
                  "[metrics_report.json](metrics_report.json).", ""])
    return "\n".join(lines)


def export_report(run_dir, output=None):
    report = build_report(run_dir)
    output = Path(output or run_dir).resolve()
    json_path, markdown_path = output / "metrics_report.json", output / "metrics_report.md"
    markdown = render_markdown(report)
    write_json(json_path, report)
    with atomic_output(markdown_path) as stream:
        stream.write(markdown)
    return json_path, markdown_path
