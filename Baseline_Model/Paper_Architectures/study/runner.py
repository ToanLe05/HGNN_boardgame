"""Execute the project experiments with one baseline and the worksheet's schedules."""

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean, stdev
import time

import numpy as np
import torch

from Experiments.config import PROJECT, configuration
from Experiments.learning import learner, play
from Experiments.selfplay_esp import opening
from Experiments.swiss import SwissPairing
from hgnn_boardgame.metrics import fingerprint
from hgnn_boardgame.population import state_hash
from hgnn_boardgame.storage import atomic_torch_save

from ..reproduction_cli import digest, write_json
from .adapters import StudyAdapter
from .evaluation import Evaluator, curves, normalized_auc
from .models import StudyActor
from .protocol import ARMS, merge_settings, smoke_config, validate_cfg

SCHEMA = "paper-project-study-v1"


def telemetry():
    return dict(episodes=0, completed=0, truncated=0, environment_steps=0, training_seconds=0.,
                actor_updates=0, critic_updates=0, fitness_games=0, fitness_steps=0, fitness_seconds=0.)


class SACPhase:
    def __init__(self, actor, adapter, cfg, domain, seed, *, target=False):
        self.actor, self.adapter, self.setup, self.domain, self.seed = actor, adapter, cfg, domain, seed
        overrides = merge_settings(cfg["sac"], cfg["target_sac"]) if target else copy.deepcopy(cfg["sac"])
        self.actor_optimizer = overrides.pop("actor_optimizer")
        self.critic_optimizer = overrides.pop("critic_optimizer")
        self.cfg = configuration(adapter.game, dict(seed=seed, threads=cfg["threads"],
                                 self_play=overrides, device=cfg["device"], board=adapter.board_kwargs))
        self.opts = self.cfg["self_play"]
        self.learner = None
        self.counts = telemetry()
        self.last_update = None

    def advance(self, episodes, opponents=()):
        if episodes < self.counts["episodes"]:
            raise ValueError("Cannot rewind SAC to an earlier episode")
        if episodes and self.learner is None:
            self.actor.requires_grad_(True)
            constructor = copy.deepcopy(self.cfg)
            for role, method in (("actor", self.actor_optimizer), ("critic", self.critic_optimizer)):
                if method != "Adam":
                    constructor["self_play"][f"{role}_optimizer_kwargs"] = {}
            self.learner = learner(self.actor, self.adapter, constructor)
            if self.actor_optimizer != "Adam":
                self.learner.actor_optimizer = getattr(torch.optim, self.actor_optimizer)(
                    self.learner.actor.parameters(), lr=self.opts["actor_lr"], **self.opts["actor_optimizer_kwargs"])
                self.learner.session.optimizer = self.learner.actor_optimizer
            if self.critic_optimizer != "Adam":
                params = list(self.learner.q1.parameters()) + list(self.learner.q2.parameters())
                self.learner.q_optimizer = getattr(torch.optim, self.critic_optimizer)(
                    params, lr=self.opts["critic_lr"], **self.opts["critic_optimizer_kwargs"])
        while self.counts["episodes"] < episodes:
            index = self.counts["episodes"]
            seed = self.seed + index
            start, _moves = opening(self.adapter, self.setup["train_opening_plies"], seed)
            side = index % 2 == 0
            other = opponents[index % len(opponents)] if opponents else self.actor
            left, right = (self.actor, other) if side else (other, self.actor)
            game = play(self.adapter, left, right, max_plies=self.domain["max_plies"],
                        temperature=self.opts["temperature"], seed=seed, board=start)
            self.learner.record_collection(game)
            self.counts["episodes"] += 1
            self.counts["truncated" if game["truncated"] else "completed"] += 1
            if game["finished"]:
                for seat in (True, False) if not opponents else (side,):
                    if game["rows"][seat]:
                        self.learner.buffer.add_episode(game["rows"][seat])
                self.learner.session.completed_games += 1
            if len(self.learner.buffer):
                self.last_update = self.learner.train_updates(self.opts["updates_per_round"], self.opts["batch_size"])
            self.counts.update({k: self.learner.training_state()[k] for k in
                                ("environment_steps", "training_seconds", "actor_updates", "critic_updates")})
        if episodes and self.counts["actor_updates"] < self.opts["min_actor_updates"]:
            raise RuntimeError("No sufficient SAC actor updates. Inspect truncation and replay or increase the move cap.")
        return dict(self.counts)


def swiss_scores(agents, adapter, opts, base_seed, max_plies, keep_games):
    remaining = opts["swiss_rounds"]
    records = [dict(candidate=i, wins=0, draws=0, losses=0, first_seat=0, second_seat=0,
                    weight_hash=state_hash(a.state_dict())) for i, a in enumerate(agents)]
    draw_points = Fraction(str(opts["pairing_draw_score"]))
    total_rounds, steps, attempted, completed = 0, 0, 0, 0
    bouts = []
    started = time.perf_counter()
    while remaining:
        block = min(remaining, len(agents) - 1)
        pairing = SwissPairing(len(agents), block, base_seed + total_rounds)
        for _ in range(block):
            joint = [r["wins"] * draw_points.denominator + r["draws"] * draw_points.numerator for r in records]
            for left, right in pairing.next_round(joint):
                for opening_index in range(opts["games_per_pair"] // 2):
                    pair_seed = base_seed + total_rounds * opts["games_per_pair"] + opening_index
                    seats = ((left, right), (right, left))
                    for retry in range(opts["pair_attempts"]):
                        start, _ = opening(adapter, opts["opening_plies"], pair_seed + retry * 101_377)
                        games = [play(adapter, agents[a], agents[b], max_plies=max_plies,
                                      temperature=opts["temperature"], seed=pair_seed, board=start) for a, b in seats]
                        attempted += len(games)
                        steps += sum(g["environment_steps"] for g in games)
                        if all(g["finished"] for g in games):
                            break
                    else:
                        raise RuntimeError(f"Swiss round {total_rounds + 1}: incomplete opening pair after retries")
                    completed += 2
                    for game, (a, b) in zip(games, seats, strict=True):
                        for player, first in ((a, True), (b, False)):
                            record = records[player]
                            record["first_seat" if first else "second_seat"] += 1
                            result = game["winner"]
                            record["draws" if result is None else "wins" if result == first else "losses"] += 1
                        if keep_games:
                            bouts.append(dict(round=total_rounds + 1, first=a, second=b, retried=retry,
                                              game={k: v for k, v in game.items() if k != "rows"}))
            total_rounds += 1
        remaining -= block
    for actor, record in zip(agents, records, strict=True):
        n = record["first_seat"] + record["second_seat"]
        if record["first_seat"] != record["second_seat"] or state_hash(actor.state_dict()) != record["weight_hash"]:
            raise ValueError("Swiss seat imbalance or mutable candidate detected")
        record["fitness"] = (record["wins"] + opts["fitness_draw_score"] * record["draws"]) / n
    return records, dict(rounds=total_rounds, attempted_games=attempted, completed_games=completed,
                         steps=steps, seconds=time.perf_counter() - started, games=bouts)


class Evolution:
    def __init__(self, actor, adapter, cfg, domain, seed):
        import cma

        self.actor, self.adapter, self.cfg, self.domain, self.seed = actor, adapter, cfg, domain, seed
        self.opts = cfg["evolution"]
        if set(self.opts["cma_options"]) & {"popsize", "CMA_mu", "seed"}:
            raise ValueError("Use population, elites, and study seed for CMA-ES")
        cma_options = dict(self.opts["cma_options"], popsize=self.opts["population"], CMA_mu=self.opts["elites"],
                           seed=max(seed, 1), verbose=-9, verb_log=0)
        self.optimizer = cma.CMAEvolutionStrategy(actor.impl.genes(), self.opts["sigma"], cma_options)
        self.counts = telemetry()

    def generation(self, number):
        candidates = self.optimizer.ask()
        population = []
        for genome in candidates:
            clone = copy.deepcopy(self.actor).eval().requires_grad_(False)
            clone.impl.set_genes(genome)
            population.append(clone)
        rows, report = swiss_scores(population, self.adapter, self.opts, self.seed + number * 100_019,
                                    self.domain["max_plies"], self.cfg["save_training_games"])
        self.optimizer.tell(candidates, [-row["fitness"] for row in rows])
        selected = sorted(range(len(rows)), key=lambda idx: (-rows[idx]["fitness"], idx))[:self.opts["elites"]]
        self.actor.load_state_dict(population[selected[0]].state_dict())
        phase = SACPhase(self.actor, self.adapter, self.cfg, self.domain, self.seed + number * 200_003)
        learned = phase.advance(self.opts["episodes_per_generation"], [population[i] for i in selected])
        # Hybrid schedule: retain CMA covariance and recenter on the SAC-updated winner.
        self.optimizer.mean[:] = self.actor.impl.genes()
        for key in learned:
            self.counts[key] += learned[key]
        self.counts["fitness_games"] += report["attempted_games"]
        self.counts["fitness_steps"] += report["steps"]
        self.counts["fitness_seconds"] += report["seconds"]
        return dict(generation=number, population=rows, elites=selected, winner=selected[0],
                    elite_genes=[candidates[index].tolist() for index in selected],
                    sac=learned, swiss=report, cma_sigma=float(self.optimizer.sigma))


def domain_descriptor(game, board_options):
    from Experiments.adapters import Adapter

    native = Adapter(game, board_options, 0)
    board = native.board()
    o = native.observe_board(board)
    n = int(o["candidates"]["node_mask"].sum())
    legal = o["candidates"]["source"]
    return [n / 169, len(legal) / 100, float((legal >= 0).float().mean()),
            float(game in ("Hex", "GameOfY", "Havannah")), float(game in ("Chess", "Xiangqi", "MiniHexchess")),
            float(getattr(board, "swap", False))]


def forest_priors(model, cfg, levels):
    if model != "Ludii_Hyper_Agents":
        return {}, None
    from sklearn.ensemble import RandomForestRegressor
    from ..Ludii_Hyper_Agents import project_training as data

    opts = cfg["model"]
    league = Path(opts["forest_dataset"] or data.DEFAULT_RUN)
    evidence, _ = data.evidence(league, opts["forest_min_pairs"])
    tracks = opts["forest_fit_tracks"]
    forbidden = {cfg["domains"][name]["game"] for label in levels for name in
                 [cfg["routes"][label][key] for key in ("target", "same-family", "cross-family")]}
    if len(set(tracks)) < 2 or any(track.split(":")[0] in forbidden for track in tracks):
        raise ValueError("Fit the Hyper-Agents prior on at least two external tracks disjoint from all experiment games")
    if not set(tracks) <= evidence.keys():
        raise ValueError(f"Hyper-Agents prior data unavailable; eligible games: {', '.join(evidence)}")
    x = [domain_descriptor(track.split(":")[0], evidence[track]["profile"].get("board", {})) for track in tracks]
    y = [[evidence[track]["target"][agent] for agent in data.POOL] for track in tracks]
    rf = RandomForestRegressor(n_estimators=opts["forest_trees"], random_state=opts["forest_seed"]).fit(x, y)
    predictions = {}
    for key, domain in cfg["domains"].items():
        predictions[key] = rf.predict([domain_descriptor(domain["game"], domain["board"])])[0].tolist()
    return predictions, dict(fit_tracks=tracks, features=x, targets=y, origin_pool=data.POOL, priors=predictions,
                             database_sha256=digest(league / "games.sqlite3"), config=opts)


def actor_for(model, adapter, cfg, seed, scratch=False):
    torch.manual_seed(seed)
    actor = StudyActor(model, adapter.game, cfg["model"], cfg["critic_init_std"]).to(cfg["device"])
    if scratch and model == "Dragonchess_CMAES":
        rng = np.random.default_rng(seed)
        shape = actor.impl.genes().shape
        actor.impl.set_genes(actor.impl.genes() + rng.normal(0, cfg["model"]["scratch_gene_sigma"], size=shape))
    return actor


def checkpoint_name(model, seed, source, target, train, test):
    return f"{seed}_{model}_{source}_{target}_{train}_{test}.pt"


def checkpoint(path, actor, adapter, phase, provenance, training):
    params = {key: tensor.detach().cpu() for key, tensor in actor.state_dict().items()}
    weight_hash = state_hash(params)
    if path.exists():
        raise FileExistsError(path)
    atomic_torch_save(dict(schema=SCHEMA, weights=params, weights_sha256=weight_hash, game=adapter.game,
                           network=actor.network_config, board=adapter.board_kwargs, rule_hashes=adapter.rule_hashes,
                           phase=phase, provenance=provenance, training=training), path)
    return weight_hash


def restore_actor(path, actor, source_adapter):
    data = torch.load(path, weights_only=True, map_location="cpu")
    identity = (data["schema"], data["network"], data["game"], data["board"], data["rule_hashes"])
    expected = (SCHEMA, actor.network_config, source_adapter.game, source_adapter.board_kwargs, source_adapter.rule_hashes)
    if identity != expected or state_hash(data["weights"]) != data["weights_sha256"]:
        raise ValueError("Study checkpoint failed schema, rule or weight validation")
    actor.load_state_dict(data["weights"], strict=True)
    return data


def adapt(model, cfg, seed, arm, source_name, target_name, source_progress, source_path, adapter_from,
          adapter_to, target, evaluator, outputs, results):
    source_label = source_name or "scratch"
    candidate = actor_for(model, adapter_to, cfg, seed, scratch=source_path is None)
    provenance = dict(seed=seed, arm=arm, source=source_label, target=target_name, TRAINprog=source_progress,
                      initial_checkpoint=str(source_path) if source_path else None)
    if source_path:
        data = restore_actor(source_path, candidate, adapter_from)
        provenance.update(source_weights_sha256=data["weights_sha256"], source_cost=data["training"])
    phase = SACPhase(candidate, adapter_to, cfg, target, seed + 500_009, target=True)
    snapshots = []
    results.mkdir(parents=True, exist_ok=False)
    for n in cfg["target_progress"]:
        train = phase.advance(n)
        ckpt = outputs / checkpoint_name(model, seed, source_label, target_name, source_progress, n)
        weight_hash = checkpoint(ckpt, candidate, adapter_to, "target", dict(provenance, TESTprog=n), train)
        if n == 0 and source_path and weight_hash != provenance["source_weights_sha256"]:
            raise ValueError("Weights changed before the zero-shot evaluation")
        scores, games = evaluator.score(candidate)
        errors = any(v["errors"] or v["illegal_moves"] or v["truncated"] for v in scores.values())
        snapshot = dict(progress=n, checkpoint=str(ckpt), weights_sha256=weight_hash, training=train, opponents=scores,
                        schedule_complete=not errors, sac=phase.last_update)
        snapshots.append(snapshot)
        write_json(results / f"target_{n:04d}.json", dict(snapshot, games=games))
        print(f"{model} seed={seed} {arm} {source_label}->{target_name} TRAIN={source_progress} TEST={n} "
              f"updates={train['actor_updates']} results=" + str({k: v["score"] for k, v in scores.items()}), flush=True)
    evaluation = curves(snapshots, cfg["evaluation"]["threshold"])
    result = dict(provenance, status="completed" if all(p["schedule_complete"] for p in snapshots) else "incomplete",
                  metrics=evaluation, checkpoints=snapshots)
    write_json(results / "curve.json", result)
    return result


def source_checkpoints(model, cfg, seed, arm, src_name, target_name, adapter, domain, outputs, results):
    actor = actor_for(model, adapter, cfg, seed)
    selected = {}
    evolution = Evolution(actor, adapter, cfg, domain, seed) if cfg["evolution"] else None
    phase = SACPhase(actor, adapter, cfg, domain, seed)
    history = []
    last = 0
    for progress in cfg["source_progress"]:
        if evolution is None:
            counts = phase.advance(progress)
        else:
            for number in range(last + 1, progress + 1):
                report = evolution.generation(number)
                write_json(results / f"swiss_{number:03d}.json", report)
            counts = dict(evolution.counts)
        name = checkpoint_name(model, seed, src_name, target_name, progress, 0)
        path = outputs / "source" / name
        id_ = checkpoint(path, actor, adapter, "source",
                         dict(seed=seed, arm=arm, source=src_name, target=target_name, TRAINprog=progress, TESTprog=0),
                         counts)
        selected[progress] = path
        history.append(dict(progress=progress, checkpoint=str(path), weights_sha256=id_, training=counts))
        last = progress
        write_json(results / "source.json", history)
    return selected


def transfer_comparisons(rows):
    """Pair the transfer and scratch results on level, seed and opponent."""
    control = {(r["level"], r["seed"]): r for r in rows if r["arm"] == "scratch"}
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] == "scratch" or not (base := control.get((row["level"], row["seed"]))):
            continue
        for name, metric in row["metrics"].items():
            if name not in base["metrics"]:
                continue
            other = base["metrics"][name]
            values = {key: metric[key] - other[key] if other[key] is not None and metric[key] is not None else None
                      for key in ("zero_shot", "final", "nAUC_episodes")}
            axes = [[point["training"]["environment_steps"] for point in item["checkpoints"]] for item in (row, base)]
            scores = [[point["opponents"][name]["score"] for point in item["checkpoints"]] for item in (row, base)]
            common = min(axis[-1] for axis in axes)
            a, b = (normalized_auc(axis, score, stop=common) for axis, score in zip(axes, scores, strict=True))
            values["nAUC_actions"] = a - b if a is not None and b is not None else None
            groups[(row["level"], row["arm"], row["TRAINprog"], name)].append(dict(seed=row["seed"],
                                                                                  common_actions=common, **values))
    result = []
    for (level, arm, progress, opponent), paired in sorted(groups.items()):
        stats = {}
        for key in ("zero_shot", "final", "nAUC_episodes", "nAUC_actions"):
            usable = [row[key] for row in paired if row[key] is not None]
            stats[key] = dict(n=len(usable), mean=mean(usable) if usable else None,
                              sd=stdev(usable) if len(usable) > 1 else None)
        result.append(dict(level=level, arm=arm, TRAINprog=progress, opponent=opponent, paired=paired, summary=stats))
    return result


def log_study(name, cfg, levels, arms, seeds, outputs, results):
    source_steps, _ = validate_cfg(name, cfg, levels, arms, seeds)
    summary = dict(status="running", baseline=name, configuration=cfg, curves=[], outputs=str(outputs), results=str(results))
    started = time.perf_counter()

    def flush():
        summary["elapsed_seconds"] = time.perf_counter() - started
        write_json(results / "summary.json", summary)

    flush()
    try:
        priors, forest = forest_priors(name, cfg, levels)
        if forest:
            summary["frozen_hyper_prior"] = forest

        def adapter_for(domain_name):
            domain = cfg["domains"][domain_name]
            adapter = StudyAdapter(domain["game"], domain["board"], cfg["encoding_cache_size"])
            adapter.forest_prior = priors.get(domain_name)
            return adapter

        for level in levels:
            route = cfg["routes"][level]
            target_name = route["target"]
            for seed in seeds:
                adapter_to = adapter_for(target_name)
                evaluator = Evaluator(route, cfg["domains"][target_name], adapter_to, seed, cfg["evaluation"])
                seed_folder = results / level / f"seed_{seed}"
                seed_folder.mkdir(parents=True)
                write_json(seed_folder / "evaluation_protocol.json", evaluator.describe())
                for arm in arms:
                    folder = Path(level) / f"seed_{seed}" / arm
                    evidence = results / folder
                    evidence.mkdir(parents=True)
                    source_name = None if arm == "scratch" else route[arm]
                    if source_name:
                        adapter_from = adapter_for(source_name)
                        refs = source_checkpoints(name, cfg, seed, arm, source_name, target_name, adapter_from,
                                                  cfg["domains"][source_name], outputs / folder, evidence)
                        phases = [(n, refs[n]) for n in source_steps]
                    else:
                        phases, adapter_from = [(0, None)], None
                    for progress, path in phases:
                        curve = adapt(name, cfg, seed, arm, source_name, target_name, progress, path,
                                      adapter_from, adapter_to, cfg["domains"][target_name], evaluator,
                                      outputs / folder, evidence / f"train_{progress:04d}")
                        summary["curves"].append(dict(curve, level=level))
                        flush()
        summary["status"] = "completed" if all(c["status"] == "completed" for c in summary["curves"]) else "incomplete"
    except Exception as error:
        summary.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary["paired_transfer_vs_scratch"] = transfer_comparisons(summary["curves"])
        flush()
    return summary


def main(name, config):
    parser = argparse.ArgumentParser(description="Run the project's SAC and cross-game study for " + name)
    parser.add_argument("command", nargs="?", choices=("plan", "run"), default="plan")
    parser.add_argument("--config", type=Path, help="Merge this JSON into the launcher configuration")
    parser.add_argument("--smoke", action="store_true", help="Opt in to reduced diagnostic settings")
    parser.add_argument("--levels", nargs="+")
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--outputs-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    cfg = merge_settings(config, json.loads(args.config.read_text(encoding="utf-8"))) if args.config else copy.deepcopy(config)
    if args.smoke:
        cfg = smoke_config(name, cfg)
    levels = args.levels or (["level1"] if args.smoke else list(cfg["routes"]))
    arms = args.arms or (["same-family", "scratch"] if args.smoke else list(ARMS))
    seeds = args.seeds or (cfg["seeds"][:1] if args.smoke else cfg["seeds"])
    if len(set(levels)) != len(levels) or len(set(arms)) != len(arms):
        parser.error("Each level or arm may be selected once")
    source, adapt_steps = validate_cfg(name, cfg, levels, arms, seeds)
    workbook = PROJECT / "LRM_Paper.xlsx"
    folder = Path(__file__).resolve().parent
    implementation = [*sorted(folder.glob("*.py")), folder.parent / "reproduction_panel.py",
                      folder.parent / "reproduction_scores.py"]
    plan = dict(schema=SCHEMA, baseline=name, seed_values=seeds, levels=levels, arms=arms,
                smoke=args.smoke, settings=cfg, torch_version=str(torch.__version__),
                implementation_sha256={path.name: digest(path) for path in implementation},
                workbook={"file": str(workbook), "sha256": digest(workbook) if workbook.is_file() else None,
                                                          "sheet": "Thí nghiệm", "range": "A42:D64"},
                evolutionary_method="CMA-ES (source only)" if cfg["evolution"] else None,
                optimization="Discrete SAC (source and target)", adapter_version=SCHEMA,
                source_milestones_used_for_adaptation=source,
                scheduled_target_checkpoints=len(levels) * len(seeds) * len(adapt_steps) *
                (sum(arm != "scratch" for arm in arms) * len(source) + int("scratch" in arms)))
    if args.command == "plan":
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    if run_id in (".", "..") or any(c not in "-_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" for c in run_id):
        parser.error("Use a simple run ID with letters, digits, hyphens or underscores")
    outputs = (args.outputs_root or PROJECT / cfg["output_root"]).resolve() / "paper_baseline_study" / name / run_id
    results = (args.results_root or PROJECT / cfg["results_root"]).resolve() / "paper_baseline_study" / name / run_id
    if outputs == results or outputs.exists() or results.exists():
        raise FileExistsError("Choose separate, fresh paths for model checkpoints and results")
    if str(cfg["device"]).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("This interpreter has no CUDA runtime")
    torch.set_num_threads(cfg["threads"])
    outputs.mkdir(parents=True)
    results.mkdir(parents=True)
    write_json(results / "protocol.json", dict(plan, fingerprint=fingerprint(plan)))
    summary = log_study(name, cfg, levels, arms, seeds, outputs, results)
    print(f"{summary['status']}: {results / 'summary.json'}", flush=True)
    return 0 if summary["status"] == "completed" else 2
