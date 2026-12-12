"""Load protocol data and plan paired experiments."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import random

ROOT = Path(__file__).resolve().parents[2]
PAIRS = {
    "hex9": "hex7", "y7": "hex7", "qubic_ludii56": "score_four",
    "qubic_standard76": "score_four", "agon": "mu_torere", "hex11": "hex7",
    "havannah5": "hex7", "reversi6": "mu_torere", "english_draughts": "mu_torere",
}
ENCODERS = ("gnn", "hgnn")
METHODS = ("sac", "global_ea", "esp")
HYBRIDS = ("sac", "sac_global", "sac_esp")
BASELINE_TARGETS = {"hex9", "hex11"}


def checksum(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_protocol(root=ROOT):
    path = Path(root) / "Experiments/cross_game_protocol_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["protocol_id"] != "cross_game_transfer_v1":
        raise ValueError("Expected cross_game_transfer_v1")
    return data, checksum(path)


def game_specs(protocol, include_standard=True):
    specs = {game["id"]: game for game in protocol["games"]}
    if include_standard:
        specs["qubic_standard76"] = {
            "id": "qubic_standard76", "family": "Qubic", "role": "development",
            "tier": "related", "lud_file": "Baseline_Model/FixedOpponents/Qubic/LudiiAdapter/standard76.lud",
            "sha256_lud": "159b15f7a70dfd52baf0dc749dbbc1f10c2eb7d0e69d8812526f1629dda8276f",
            "options": [], "board_sites_ludii": 64, "layout": "cube_z_major",
        }
    return specs


def stream_seed(split, game, seed, purpose, replicate=0, seat=0):
    key = ["cross_game_transfer_v1", split, game, seed, purpose, replicate, seat]
    digest = sha256(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rng(split, game, seed, purpose, replicate=0, seat=0):
    return random.Random(stream_seed(split, game, seed, purpose, replicate, seat))


@dataclass(frozen=True, order=True)
class Arm:
    encoder: str
    method: str
    initialization: str

    @property
    def key(self):
        return f"{self.encoder}.{self.method}.{self.initialization}"


def arms_for(profile, question, target, chosen=None):
    def paired(encoder, method):
        return [Arm(encoder, method, init) for init in ("scratch", "transfer")]

    if profile == "v1":
        if question == "p1":
            return paired("gnn", "sac")
        if question == "p2":
            return [a for encoder in ENCODERS for a in paired(encoder, "sac")]
        if question == "p3":
            if chosen not in ENCODERS:
                raise ValueError("P3 requires a representation selected on development")
            return [Arm(chosen, method, "transfer") for method in METHODS]
        if question == "factorial":
            return [Arm(e, m, "transfer") for e in ENCODERS for m in METHODS]
    if profile == "table":
        if question == "p1":
            arms = paired("hgnn", "sac_esp")
            if target in BASELINE_TARGETS:
                arms += paired("soemers_hex", "alphazero")
            return arms
        if question == "p2":
            return [a for encoder in ENCODERS for a in paired(encoder, "sac_esp")]
        if question == "p3":
            return [a for method in HYBRIDS for a in paired("hgnn", method)]
        if question == "factorial":
            return [a for encoder in ENCODERS for method in HYBRIDS for a in paired(encoder, method)]
    raise ValueError(f"Unknown experiment {profile}/{question}")


@dataclass(frozen=True)
class Settings:
    size: str
    target_steps: int
    source_steps: int
    fractions: tuple[float, ...]
    max_moves: int
    pairs_per_opponent: int
    population: int
    collaborations: int
    parents: int
    elites: int
    top_k: int
    mutation_rate: float
    mutation_sigma: float
    parent_a_probability: float
    rl_steps_per_team: int
    sac_lr: float
    critic_lr: float
    gamma: float
    alpha: float
    tau: float
    batch_size: int
    replay_capacity: int
    warmup: int
    update_every: int
    search_rollouts: int
    baseline_rollouts: int
    baseline_warmup: int
    baseline_update_every: int
    threshold: float
    bootstrap_repetitions: int

    @property
    def milestones(self):
        return tuple(sorted({int(self.target_steps * fraction) for fraction in self.fractions}))

    @property
    def split(self):
        return {"smoke": "engineering", "pilot": "development", "final": "final"}[self.size]


def settings_for(protocol, root, size):
    budget = protocol["budgets"]
    ea = protocol["evolution"]
    variation = ea["variation"]
    sac = protocol["source_pretraining"]["sac"]
    opponent = protocol["opponents"]
    top_k = json.loads((Path(root) / "agent_config.json").read_text(encoding="utf-8"))["evolution_top_k"]
    settings = Settings(
        size=size, target_steps=budget["target_final_steps_per_game_seed_arm" if size == "final"
                                      else "target_pilot_steps_per_game_seed_arm"],
        source_steps=protocol["source_pretraining"]["steps_per_game_per_seed"],
        fractions=tuple(budget["checkpoint_fractions"]), max_moves=budget["max_decisions_per_game"],
        pairs_per_opponent=opponent["final_pairs_per_opponent_checkpoint" if size == "final"
                                    else "development_pairs_per_opponent_checkpoint"],
        population=ea["genomes_per_subpopulation"], collaborations=ea["collaborations_per_genome"],
        parents=variation["parents_from_top"], elites=variation["elite_genomes_per_pool"],
        top_k=top_k, mutation_rate=variation["mutation_probability_per_scalar"],
        mutation_sigma=variation["mutation_sigma"], parent_a_probability=variation["parent_a_probability"],
        rl_steps_per_team=256, sac_lr=sac["actor_lr"], critic_lr=sac["critic_lr"],
        gamma=sac["gamma"], alpha=sac["entropy_alpha"], tau=sac["target_tau"],
        batch_size=sac["batch_size"], replay_capacity=sac["replay_capacity"],
        warmup=sac["replay_warmup_transitions"], update_every=sac["environment_steps_per_gradient_update"],
        search_rollouts=128 if size == "final" else 32, baseline_rollouts=16,
        baseline_warmup=64, baseline_update_every=16, threshold=protocol["metrics"]["threshold"],
        bootstrap_repetitions=10000,
    )
    if size == "smoke":
        settings = replace(settings, source_steps=640, target_steps=640, pairs_per_opponent=1,
                           population=2, parents=2, top_k=1, rl_steps_per_team=20,
                           batch_size=4, warmup=4, update_every=4, search_rollouts=2,
                           baseline_rollouts=2, baseline_warmup=8, baseline_update_every=4,
                           bootstrap_repetitions=100)
    if not 1 <= settings.elites < settings.population or not 1 <= settings.parents <= settings.population:
        raise ValueError("Invalid population settings")
    if not 1 <= settings.top_k <= settings.population * settings.collaborations:
        raise ValueError("evolution_top_k exceeds available policies")
    return settings


def targets_for(protocol, profile, question, size, explicit=None):
    games = game_specs(protocol, include_standard=profile == "table")
    if question not in ("p1", "p2", "p3", "factorial", "all"):
        raise ValueError(question)
    if explicit:
        targets = list(dict.fromkeys(explicit))
        expected = "final" if size == "final" else "development"
        if any(target not in games or games[target]["role"] != expected for target in targets):
            raise ValueError(f"Only {expected} targets are allowed for {size}: {targets}")
        return targets
    if size == "smoke":
        return ["qubic_standard76"] if profile == "table" else ["y7"]
    if size == "final":
        return [game["id"] for game in games.values() if game["role"] == "final"]
    if profile == "table":
        return ["qubic_standard76", "hex9"]
    if question in ("p1", "p2", "p3"):
        return list(protocol["experiments"][f"rq{question[-1]}"]["pilot_targets"])
    return list(protocol["experiments"]["rq2"]["pilot_targets"])
