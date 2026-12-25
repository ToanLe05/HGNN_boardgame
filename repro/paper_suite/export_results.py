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


RUN_COLUMNS = ("run", "model", "environment_mode", "preset", "seed", "requested_stage",
               "game", "status", "reason", "manifest")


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


def export(source, destination):
    if not source.is_dir():
        raise ValueError(f"Run folder not found: {source}")
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Put the report outside the raw run folder")

    runs, details, scores, curves, suite_statuses = [], {}, [], [], []
    plots = []
    for path in sorted(source.rglob("run.json")):
        data = read_json(path)
        if data.get("preset") != "paper":
            continue
        run = path.parent.relative_to(source).as_posix()
        runs.append({**{key: data.get(key) for key in RUN_COLUMNS}, "run": run, "manifest": str(path)})
        details[run] = data

        match_csv = path.with_name("win_score.csv")
        if match_csv.is_file():
            scores.extend({"run": run, **row} for row in read_csv(match_csv))

        match_json = path.with_name("win_score.json")
        if not match_json.is_file():
            continue
        result = read_json(match_json)
        for name, opponents in result["curves"].items():
            phase = result["series"][name]
            graph = None
            if any(row["nAUC_actions"] is not None for row in opponents.values()):
                graph = f"plots/curve-{len(plots) + 1:03d}.png"
                plots.append((graph, data, name, phase, opponents))
            for opponent, row in opponents.items():
                curves.append({"run": run, "model": data["model"], "mode": data["environment_mode"],
                               "seed": data["seed"], "series": name, "game": phase["game"],
                               "board": json.dumps(phase["board"], ensure_ascii=False, sort_keys=True),
                               "opponent": opponent, "plot": graph, **row})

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
             ("run", "model", "mode", "seed", "series", "game", "board", "opponent",
              "first_action", "last_action", "nAUC_actions", "plot"), curves)
    if plots:
        (destination / "plots").mkdir()
    for graph, run, name, phase, opponents in plots:
        draw_curves(destination / graph, run, name, phase, opponents)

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
