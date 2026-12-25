"""Collect paper-run manifests, scores and measured curves for a Windows reader."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Baseline_Model.Paper_Architectures.reproduction_cli import write_json
from Baseline_Model.Paper_Architectures.reproduction_scores import normalized_auc


RUN_COLUMNS = ("run", "model", "environment_mode", "preset", "seed", "requested_stage",
               "game", "status", "reason", "win_score_status", "win_score_notes", "manifest")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, required_columns, rows):
    columns = dict.fromkeys((*required_columns, *(key for row in rows for key in row)))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def draw_curves(path, run, name, phase, metrics):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.5, 4.8))
    axis = figure.subplots()
    points = phase["checkpoints"]
    steps = [point["training"]["environment_steps"] for point in points]
    for opponent, summary in metrics.items():
        area = summary["nAUC_actions"]
        if area is not None:
            scores = [point["opponents"][opponent]["score"] for point in points]
            axis.plot(steps, scores, marker="o", label=f"{opponent} (nAUC {area:.3f})")
    axis.set(title=f"{run['model']} ({run['environment_mode']}) · {phase['game']}\n{name}",
             xlabel="Training environment actions", ylabel="Win score", ylim=(-0.04, 1.04))
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(path, dpi=160, bbox_inches="tight")


def comparison_key(phase, opponent):
    protocol = phase.get("protocol", {})
    if protocol.get("source") != "paired fixed-opponent evaluation":
        return None
    spec = next((entry for entry in protocol["opponents"] if entry["id"] == opponent), None)
    if spec is None:
        return None
    paired = {key: value for key, value in protocol.items()
              if key not in {"opponents", "candidate_inference"}}
    return json.dumps({"game": phase["game"], "board": phase["board"], "opponent": spec,
                       "evaluation": paired}, ensure_ascii=False, sort_keys=True)


def export_comparisons(destination, groups):
    rows = []
    plot_count = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        start = max(row["first_action"] for row, _, _ in members)
        stop = min(row["last_action"] for row, _, _ in members)
        if stop <= start:
            continue

        from matplotlib.figure import Figure

        plot_count += 1
        plot = f"plots/comparison-{plot_count:03d}.png"
        group = members[0][0]
        figure = Figure(figsize=(9.2, 5.5))
        axis = figure.subplots()
        for line, (row, steps, points) in enumerate(members, start=1):
            area = normalized_auc(steps, points, start=start, stop=stop)
            label = f"{line}. {row['model']} {row['mode']} / {row['series']} ({area:.3f})"
            axis.plot(steps, points, marker="o", label=label)
            rows.append({**row, "line": line, "overlap_start": start, "overlap_end": stop,
                         "nAUC_overlap": area, "plot": plot})
        axis.set(title=f"{group['game']} vs {group['opponent']} · seed {group['seed']}",
                 xlabel="Training environment actions", ylabel="Win score",
                 xlim=(start, stop), ylim=(-0.04, 1.04))
        axis.grid(alpha=0.2)
        axis.legend(fontsize="small")
        (destination / "plots").mkdir(exist_ok=True)
        figure.savefig(destination / plot, dpi=160, bbox_inches="tight")
    return rows


def export(source, destination):
    if not source.is_dir():
        raise ValueError(f"Run folder not found: {source}")
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Put the report outside the raw run folder")

    runs, details, scores, curves, suite_statuses = [], {}, [], [], []
    plots, groups = [], {}
    for path in sorted(source.rglob("run.json")):
        data = read_json(path)
        if data.get("preset") != "paper":
            continue
        run = path.parent.relative_to(source).as_posix()
        index = {**{key: data.get(key) for key in RUN_COLUMNS}, "run": run, "manifest": str(path)}
        runs.append(index)
        details[run] = data

        match_csv = path.with_name("win_score.csv")
        if match_csv.is_file():
            scores.extend({"run": run, **row} for row in read_csv(match_csv))

        match_json = path.with_name("win_score.json")
        if not match_json.is_file():
            continue
        result = read_json(match_json)
        index["win_score_status"] = result.get("status")
        index["win_score_notes"] = " | ".join(result.get("notes", []))
        complete_run = data["status"] == "completed" and result.get("run_status") == "completed"
        for name, opponents in result["curves"].items():
            phase = result["series"][name]
            graph = None
            if any(row["nAUC_actions"] is not None for row in opponents.values()):
                graph = f"plots/curve-{len(plots) + 1:03d}.png"
                plots.append((graph, data, name, phase, opponents))
            for opponent, row in opponents.items():
                curve = {"run": run, "model": data["model"], "mode": data["environment_mode"],
                         "status": data["status"], "seed": data["seed"], "series": name,
                         "game": phase["game"], "board": json.dumps(phase["board"], ensure_ascii=False, sort_keys=True),
                         "opponent": opponent, "plot": graph, **row}
                curves.append(curve)
                if complete_run and row["nAUC_actions"] is not None:
                    key = comparison_key(phase, opponent)
                    if key is not None:
                        steps = [point["training"]["environment_steps"] for point in phase["checkpoints"]]
                        points = [point["opponents"][opponent]["score"] for point in phase["checkpoints"]]
                        groups.setdefault((data["seed"], key), []).append((curve, steps, points))

    for path in sorted(source.rglob("suite_status.csv")):
        suite = path.parent.relative_to(source).as_posix()
        suite_statuses.extend({"suite": suite, **row} for row in read_csv(path))
    if not runs and not suite_statuses:
        raise ValueError(f"No paper runs or suite status files found in {source}")

    destination.mkdir(parents=True, exist_ok=False)
    save_csv(destination / "runs.csv", RUN_COLUMNS, runs)
    save_csv(destination / "suite_status.csv", ("suite", "Run", "Status", "Detail"), suite_statuses)
    write_json(destination / "paper_metrics.json", details)
    save_csv(destination / "win_score.csv",
             ("run", "model", "environment_mode", "seed", "series", "game", "board", "opponent",
              "environment_steps", "score", "nAUC_actions"), scores)
    save_csv(destination / "nauc_actions.csv",
             ("run", "model", "mode", "status", "seed", "series", "game", "board", "opponent",
              "first_action", "last_action", "nAUC_actions", "plot"), curves)
    if plots:
        (destination / "plots").mkdir()
    for graph, run, name, phase, opponents in plots:
        draw_curves(destination / graph, run, name, phase, opponents)

    comparisons = export_comparisons(destination, groups)
    save_csv(destination / "nauc_common.csv",
             ("run", "model", "mode", "seed", "series", "game", "board", "opponent",
              "overlap_start", "overlap_end", "nAUC_overlap", "plot", "line"), comparisons)

    print(f"Results: {destination}")
    print(f"Paper manifests: {len(runs)}. Win-score rows: {len(scores)}. Plots: {len(plots)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/paper_reproduction")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or (ROOT / "results/paper_reproduction" /
                                   datetime.now().strftime("summary-%Y%m%d-%H%M%S-%f"))
    try:
        export(args.input.resolve(), destination.resolve())
    except (OSError, ValueError) as error:
        parser.exit(2, f"Report export stopped: {error}\n")


if __name__ == "__main__":
    main()
