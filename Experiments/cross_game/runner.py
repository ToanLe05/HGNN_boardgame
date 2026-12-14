"""Run adaptation and score only frozen milestones using the paired protocol."""

from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter
import platform

import torch

from hgnn_boardgame.population import state_hash
from .artifacts import write_json
from .baseline import BASELINE, MODEL_REVISION, AlphaZero, HexPolicy
from .encoding import Encoder
from .evolution import Evolution
from .learning import Collector, SAC
from .ludii import Suite
from .metrics import curve, select_representation, summarize
from .model import load_actor, new_actor, save_actor
from .play import Meter, actor_move, panel
from .protocol import ENCODERS, PAIRS, arms_for, checksum, game_specs, read_protocol, stream_seed, targets_for

QUESTIONS = ("p1", "p2", "p3", "factorial")


class Experiment:
    def __init__(self, root, output, profile, settings, *, jvm=None, device="cpu", width=64):
        self.root, self.output = Path(root), Path(output)
        self.protocol, self.protocol_hash = read_protocol(root)
        self.specs = game_specs(self.protocol)
        self.profile, self.settings, self.device, self.width = profile, settings, device, width
        self.suite = Suite(self.root, self.output / "java", self.protocol, jvm)
        self.encoders = {}
        self.pretrained = {}
        self.adapted = {}
        self.reports = {}
        self.fitted_opponent = None
        self.sources = []

    def encoder(self, game):
        if game not in self.encoders:
            self.encoders[game] = Encoder(self.suite.environment(game))
        return self.encoders[game]

    def hardware(self):
        return {"torch": str(torch.__version__), "device": str(self.device),
                "cpu": platform.processor() or platform.machine(),
                "gpu": torch.cuda.get_device_name(torch.device(self.device)) if str(self.device).startswith("cuda") else None,
                "threads": torch.get_num_threads()}

    def source_for(self, target, encoder, seed, *, archive=False):
        if archive or self.profile == "v1":
            games = tuple(self.protocol["source_pretraining"]["games"])
        else:
            games = (PAIRS[target],)
        if any(self.specs[game]["role"] != "source" for game in games):
            raise ValueError("Attempted pretraining on a target")
        method = ("alphazero" if encoder == "soemers_hex" else
                  "sac" if self.profile == "v1" or archive else "sac_esp")
        key = (encoder, method, games, seed, archive)
        if key in self.pretrained:
            return self.pretrained[key]
        path = self.output / "sources" / f"{encoder}.{method}.{'-'.join(games)}.{seed}{'.archive' if archive else ''}.pt"
        initial_seed = stream_seed(self.settings.split, "+".join(games), seed, f"source_init_{encoder}")
        print(f"[source] {path.stem} | {len(games) * self.settings.source_steps} steps", flush=True)
        started = perf_counter()
        k = self.settings.source_steps
        per_game = {}
        generation_records = []
        if encoder == "soemers_hex":
            actor = HexPolicy(self.suite.environment(games[0]), initial_seed, self.device)
            initial_hash = state_hash(actor.net.state_dict())
            meter = Meter(k, phase="source_alphazero")
            AlphaZero(actor, self.settings, initial_seed).run(meter)
            per_game[games[0]] = meter
        else:
            actor = new_actor(encoder, initial_seed, width=self.width, device=self.device)
            initial_hash = state_hash(actor.state_dict())
            if method == "sac":
                learner = SAC(actor, self.settings, initial_seed)
                per_game = {game: Meter(k, phase="source_selfplay") for game in games}
                collectors = {game: Collector(self.encoder(game), learner, self.settings, seed,
                                               "source_selfplay", self_play=True) for game in games}
                # Preserve replay and optimizer across equally budgeted source games.
                for start in range(0, k, 256):
                    for game in games:
                        for _ in range(min(256, k - start)):
                            collectors[game].step(per_game[game])
                for game in games:
                    collectors[game].close_budget(per_game[game])
            else:
                for game in games:
                    meter = Meter(k)
                    evolution = Evolution(actor, self.encoder(game), self.settings, seed, method)
                    evolution.run(meter)
                    generation_records.extend(evolution.records)
                    actor = evolution.reported
                    per_game[game] = meter
        if any(meter.spent != k for meter in per_game.values()):
            raise RuntimeError("Incomplete source budget")
        record = {"games": games, "seed": seed, "steps_per_game": k, "method": method,
                  "telemetry_version": 1,
                  "initial_weights_sha256": initial_hash, "encoder": encoder, "archive": archive,
                  "compute_by_game": {game: dict(meter.counts) for game, meter in per_game.items()},
                  "seconds": perf_counter() - started,
                  "completed_generations": sum(row["complete"] for row in generation_records)}
        digest = (actor.save(path, **record) if encoder == "soemers_hex" else save_actor(actor, path, **record))
        if self.settings.size != "smoke" and digest == initial_hash:
            raise RuntimeError(f"Source training left actor unchanged: {path.stem}")
        record.update({"weights_sha256": digest, "file_sha256": checksum(path),
                       "checkpoint": path.relative_to(self.output).as_posix(),
                       "weights_changed": digest != initial_hash})
        if generation_records:
            write_json(path.with_suffix(".evolution.json"), generation_records)
        self.sources.append(record)
        self.pretrained[key] = record
        write_json(self.output / "sources.json", self.sources)
        return record

    def initialize(self, target, seed, arm, source):
        init_seed = stream_seed(self.settings.split, target, seed, f"scratch_actor_{arm.encoder}")
        if source and checksum(self.output / source["checkpoint"]) != source["file_sha256"]:
            raise ValueError("Source checkpoint was modified after pretraining")
        if arm.encoder == "soemers_hex":
            target_env = self.encoder(target).env
            if source is None:
                return HexPolicy(target_env, init_seed, self.device), None
            source_model, _ = HexPolicy.load(self.output / source["checkpoint"],
                                            self.encoder(source["games"][0]).env, self.device)
            actor, mapping = source_model.transfer(target_env, init_seed, zero_shot=True)
            if mapping["unmapped_channels"]:
                raise ValueError("A new channel needs separate zero-shot and fine-tune initialization")
            return actor, mapping
        if source is None:
            return new_actor(arm.encoder, init_seed, width=self.width, device=self.device), None
        actor, saved = load_actor(self.output / source["checkpoint"], self.device)
        if actor.config["encoder"] != arm.encoder or saved["weights_sha256"] != source["weights_sha256"]:
            raise ValueError("Unexpected source initialization")
        return actor, None

    def adapt(self, target, seed, arm):
        key = (target, seed, arm)
        if key in self.adapted:
            return
        source = self.source_for(target, arm.encoder, seed) if arm.initialization == "transfer" else None
        model, mapping = self.initialize(target, seed, arm, source)
        s = self.settings
        encoder = self.encoder(target)
        encoder_before = encoder.token_counts.copy()
        meter = Meter(s.target_steps, phase="adaptation")
        folder = self.output / "runs" / target / str(seed) / arm.key
        print(f"[target] {target} | {seed} | {arm.key} | {s.target_steps} steps", flush=True)
        work = None
        evolutionary = arm.method in ("global_ea", "esp", "sac_global", "sac_esp")
        marks = iter(s.milestones)
        next_mark = next(marks)
        points = []
        started = perf_counter()

        def record(step):
            nonlocal next_mark
            if step != next_mark:
                return
            effective_actor = work.reported if work else model
            path = folder / f"step_{step:07d}.pt"
            meta = {"target": target, "seed": seed, "arm": asdict(arm), "step": step,
                    "source_sha256": source["weights_sha256"] if source else None}
            digest = effective_actor.save(path, **meta) if arm.encoder == "soemers_hex" else save_actor(effective_actor, path, **meta)
            points.append({"step": step, "weights_sha256": digest,
                           "checkpoint": path.relative_to(self.output).as_posix(),
                           "compute": dict(meter.counts),
                           "completed_generations": work.generation if work else 0 if evolutionary else None,
                           "adaptation_elapsed_seconds": perf_counter() - started})
            next_mark = next(marks, None)

        record(0)
        if evolutionary:
            work = Evolution(model, encoder, s, seed, arm.method)
        meter.boundary = record
        adaptation_seed = stream_seed(s.split, target, seed, "adaptation_learning")
        if work:
            work.run(meter)
            write_json(folder / "evolution.json", work.records)
        elif arm.method == "alphazero":
            AlphaZero(model, s, adaptation_seed).run(meter)
        else:
            learner = SAC(model, s, adaptation_seed)
            collector = Collector(encoder, learner, s, seed, "target_sac",
                                  self_play=self.profile == "table")
            while meter.remaining:
                collector.step(meter)
            collector.close_budget(meter)
        record(meter.spent)
        if meter.spent != s.target_steps or [p["step"] for p in points] != list(s.milestones):
            raise RuntimeError(f"Milestone or budget mismatch for {target}/{arm.key}")
        if source and points[0]["weights_sha256"] != source["weights_sha256"]:
            raise RuntimeError("Target actor changed before the zero-shot checkpoint")
        self.adapted[key] = {
            "target": target, "seed": seed, "arm": asdict(arm), "milestones": points,
            "telemetry_version": 1, "adaptation_seconds": perf_counter() - started,
            "budget": s.target_steps, "compute": dict(meter.counts), "source": source, "baseline_mapping": mapping,
            "encoded_action_tokens": dict(encoder.token_counts - encoder_before),
        }
        write_json(folder / "adaptation.json", self.adapted[key])

    def score(self, key):
        if key in self.reports:
            return
        target, seed, arm = key
        settings = self.settings
        report = self.adapted[key]
        encoder = self.encoder(target)
        started = perf_counter()
        report["rule_relations"] = encoder.geometry.provenance()
        for point in report["milestones"]:
            encoder_before = encoder.token_counts.copy()
            path = self.output / point["checkpoint"]
            if arm.encoder == "soemers_hex":
                actor, saved = HexPolicy.load(path, encoder.env, self.device)
                policy = actor.play
            else:
                actor, saved = load_actor(path, self.device)
                def policy(position, random, meter):
                    return actor_move(actor, encoder, position, random, meter)

            if saved["weights_sha256"] != point["weights_sha256"]:
                raise ValueError(f"Checkpoint no longer matches the adaptation record: {path}")
            score_started = perf_counter()
            point.update({"evaluation": panel(encoder.env, encoder, policy, settings, seed,
                                               archive=self.fitted_opponent, count_caps=self.profile == "v1"),
                          "scoring_seconds": perf_counter() - score_started,
                          "encoded_action_tokens_scoring": dict(encoder.token_counts - encoder_before)})
        report["curve"] = curve(report["milestones"], settings.threshold,
                                budget=report["budget"], expected_steps=settings.milestones)
        report["scoring_seconds"] = perf_counter() - started
        if point["step"] != report["budget"]:
            raise RuntimeError("Held-out test requires the budget-end checkpoint")
        started = perf_counter()
        encoder_before = encoder.token_counts.copy()
        evaluation = panel(encoder.env, encoder, policy, settings, seed, archive=self.fitted_opponent,
                           count_caps=self.profile == "v1", purpose="heldout")
        report["final_test"] = {
            "step": point["step"], "checkpoint": point["checkpoint"], "weights_sha256": point["weights_sha256"],
            "evaluation": evaluation, "seconds": perf_counter() - started,
            "encoded_action_tokens": dict(encoder.token_counts - encoder_before),
        }
        self.reports[key] = report
        write_json(self.output / "runs" / target / str(seed) / arm.key / "results.json", report)
        print(f"[scored] {target} | {seed} | {arm.key} | nAUC {report['curve']['nauc']}", flush=True)

    def question_jobs(self, stage, targets, seeds, selected):
        return [(target, seed, arm) for target, seed in product(targets, seeds)
                for arm in arms_for(self.profile, stage, target, selected)]

    def execute(self, phases, targets, seeds, validation=None):
        started = perf_counter()
        result = {
            "protocol_sha256": self.protocol_hash, "profile": self.profile, "size": self.settings.size,
            "settings": asdict(self.settings), "hardware": self.hardware(),
            "baseline": {"adapter": BASELINE, "revision": MODEL_REVISION} if self.profile == "table" else None,
            "experiments": {},
        }
        selected = validation["chosen"] if validation else None
        result["p2_selection"] = validation
        if selected and selected not in ENCODERS:
            raise ValueError("Unknown validation representation")
        if self.settings.size == "final":
            # Set all initial conditions, including the scoring opponent,
            # before any target data are collected.
            jobs = {job for phase in phases for job in self.question_jobs(phase, targets[phase], seeds, selected)}
            for target, seed, arm in sorted(jobs):
                if arm.initialization == "transfer":
                    self.source_for(target, arm.encoder, seed)
            archive = self.source_for(None, "gnn", self.protocol["seeds"]["archive"], archive=True)
            self.fitted_opponent, _ = load_actor(self.output / archive["checkpoint"], self.device)
            result["archive"] = archive
            write_json(self.output / "locked_sources.json", {"sources": self.sources,
                                                               "archive": archive, "validation": validation})
            for job in sorted(jobs):
                self.adapt(*job)
        for phase in phases:
            jobs = self.question_jobs(phase, targets[phase], seeds, selected)
            for job in jobs:
                self.adapt(*job)
            for job in jobs:
                self.score(job)
            subset = {job: self.reports[job] for job in jobs}
            result["experiments"][phase] = {
                "targets": targets[phase], "seeds": list(seeds),
                "runs": [{"game": target, "seed": seed, "arm": arm.key,
                          "report": f"runs/{target}/{seed}/{arm.key}/results.json"} for target, seed, arm in jobs],
                **summarize(self.profile, phase, subset, targets[phase], seeds, self.specs, self.settings, selected),
            }
            if phase == "p2" and self.profile == "v1" and self.settings.size != "final":
                result["p2_selection"] = select_representation(subset, targets[phase], seeds, self.specs)
                if validation is None:
                    selected = result["p2_selection"]["chosen"]
            result["execution_seconds"] = perf_counter() - started
            write_json(self.output / "summary.json", result)
        return result


def phase_targets(protocol, profile, phase, size, explicit_targets, validation):
    phases = list(QUESTIONS) if phase == "all" else [phase]
    if profile == "v1" and "p3" in phases and validation is None:
        if size == "final":
            raise ValueError("Final P3 needs a pilot P2 summary via --validation")
        if "p2" not in phases:
            phases.insert(0, "p2")
    targets = {q: targets_for(protocol, profile, q, size, explicit_targets) for q in phases}
    return phases, targets
