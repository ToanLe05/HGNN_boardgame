"""Execute the author's fit and PMML export with an explicit data split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys


def game_key(name):
    name = name.removesuffix(".lud").casefold()
    return "".join(letter for letter in name if letter.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author", type=Path)
    parser.add_argument("trees", type=int)
    parser.add_argument("report", type=Path)
    parser.add_argument("--exclude-eval-games", action="store_true")
    parser.add_argument("--agent-training-list", type=Path)
    args = parser.parse_args()
    models = args.author / "Models"
    sys.path.insert(0, str(models))
    import sklearn
    import sklearn2pmml
    from sklearn.ensemble import RandomForestRegressor
    import ModelProcessor as author

    versions = dict(scikit_learn=sklearn.__version__, sklearn2pmml=sklearn2pmml.__version__)
    if versions["scikit_learn"].startswith("1.6.") and tuple(map(int, versions["sklearn2pmml"].split(".")[:2])) < (0, 118):
        raise RuntimeError("Scikit-Learn 1.6 requires sklearn2pmml >=0.118; see requirements.txt")
    native = (args.author / "Agents/src/experiments/utils/EvalDataUtility.java").read_text(encoding="utf-8")
    rosters = re.search(r"List<String> evalGames = Arrays\.asList\((.*?)\);", native, re.S).group(1)
    test = {game_key(name) for name in re.findall(r'"([^"]+)"', rosters)}
    agents, heuristics = author.load_target_data()
    raw = {"agents": agents, "heuristics": heuristics}
    selected_input = raw.copy()
    if args.agent_training_list:
        keys = {game_key(name.strip()) for name in args.agent_training_list.read_text(
            encoding="utf-8-sig").splitlines() if name.strip()}
        agents = agents[agents["GameName"].map(game_key).isin(keys)]
        if not keys or set(agents["GameName"].map(game_key)) != keys:
            raise ValueError("Agent training list contains missing names or is empty")
        selected_input["agents"] = agents
    fit_info = {}
    for name, data in selected_input.items():
        if args.exclude_eval_games:
            data = data[~data["GameName"].map(game_key).isin(test)]
            selected_input[name] = data
        _, labels, used = author.prepare_data(data)
        if len(used) < 2 or used.nunique() != len(used):
            raise ValueError(f"{name} requires at least two unique games")
        actual_keys = set(used.map(game_key))
        if args.exclude_eval_games and actual_keys & test:
            raise ValueError(f"{name} fit contains a held-out game")
        fit_info[name] = dict(labelled_rows=len(raw[name]), fit_rows=len(used), targets=list(labels.columns),
                              overlapping_eval_games=sorted(name for name in used if game_key(name) in test))
    # The default public snapshot runs the exact historical training script.
    if args.trees == 150 and not args.exclude_eval_games and not args.agent_training_list:
        runpy.run_path(str(models / "CreatePMMLs.py"), run_name="__main__")
    else:
        for name in ("heuristics", "agents"):
            path = args.author / "Agents/src/agents/models" / name
            author.export_pmml(selected_input[name], RandomForestRegressor(random_state=69, n_estimators=args.trees), str(path))
    report = dict(versions=versions, roster_games=len(test), exclude_eval_games=args.exclude_eval_games,
                  agent_training_list=str(args.agent_training_list) if args.agent_training_list else None,
                  agent_training_list_sha256=sha256(args.agent_training_list.read_bytes()).hexdigest()
                  if args.agent_training_list else None, inputs=fit_info)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
