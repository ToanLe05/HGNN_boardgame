"""Study defaults transcribed from Thí nghiệm A42:D64."""

from copy import deepcopy
from math import isfinite

from ..reproduction_scores import PANEL_DEFAULTS


DOMAINS = {
    "Hex5x5": {"game":"Hex", "board":{"size":5, "swap":True}, "max_plies":26},
    "Hex7x7": {"game":"Hex", "board":{"size":7, "swap":True}, "max_plies":50},
    "GameOfY7": {"game":"GameOfY", "board":{"size":7, "variant":"triangle", "swap":False}, "max_plies":28},
    "Chess": {"game":"Chess", "board":{}, "max_plies":700},
    "Xiangqi": {"game":"Xiangqi", "board":{}, "max_plies":650},
}
ROUTES = {
    "level1": {"target":"Hex7x7", "same-family":"Hex5x5", "cross-family":"Chess", "fixed":"Ludii MC-GRAVE"},
    "level2": {"target":"GameOfY7", "same-family":"Hex5x5", "cross-family":"Chess", "fixed":"Ludii MC-GRAVE"},
    "level3": {"target":"Xiangqi", "same-family":"Chess", "cross-family":"Hex5x5", "fixed":"Pikafish 2026-09-06"},
}
ARMS = ("same-family", "cross-family", "scratch")
SOURCE_NO_EA = [0, 250, 625, 1200, 2500]
SOURCE_CMA_ES = [0, 5, 12, 25, 50]
ADAPTATION = [0, 5, 12, 25, 50]
SAC = {
    "actor_lr":1e-4, "critic_lr":3e-4, "actor_optimizer":"Adam", "critic_optimizer":"Adam",
    "actor_optimizer_kwargs":{}, "critic_optimizer_kwargs":{},
    "gamma":.99, "entropy_alpha":.02, "prior_weight":0., "prior_value_weight":0.,
    "target_tau":.005, "huber_beta":1., "actor_grad_clip":5., "critic_grad_clip":5.,
    "critic_warmup":8, "min_actor_updates":1, "batch_size":16, "replay_capacity":20000,
    "updates_per_round":4, "temperature":1., "freeze":[],
}
EVALUATION = deepcopy(PANEL_DEFAULTS)
EVOLUTION = {
    "population":20, "elites":10, "sigma":1., "swiss_rounds":50, "games_per_pair":2,
    "pair_attempts":3, "opening_plies":2, "temperature":1., "pairing_draw_score":.5,
    "fitness_draw_score":0., "episodes_per_generation":50, "cma_options":{},
}
MODEL_DEFAULTS = {
    "AlphaViT": dict(width=512, depth=4, heads=8, expansion=2, position_size=16, patch_size=5, dropout=.1),
    "GNN_Hex": dict(width=35, depth=10, head_depth=2),
    "Searchless_Chess": dict(width=256, depth=8, heads=8, expansion=4, bins=128, max_sites=190, candidate_chunk=32),
    "Polygames": dict(width=32, init_grid=10, convolution=dict(bn=True, nnsize=2, nb_layers_per_net=6,
                                                               nb_nets=10, global_pooling=0., activation_function="relu")),
    "KLENT": dict(width=128, depth=6, head_channels=2, bn_eps=1e-3, bn_momentum=.01),
    "Go_Adversary": dict(width=96, depth=6, global_width=32, global_blocks=[2, 4], head_width=32),
    "Ludii_Hyper_Agents": dict(width=32, expert_scale=1., forest_trees=150, forest_seed=69, forest_min_pairs=1,
                              forest_fit_tracks=["Agon", "Toono"], forest_dataset=None),
    "Dragonchess_CMAES": dict(score_scale=600., piece_values=[100.,100.,320.,330.,500.,900.,0.,210.,450.],
                             positional_scale=[30.,15.,18.,15.,30.,60.,40.,25.,35.,20.], scratch_gene_sigma=.04),
}


def merge_settings(base, overrides):
    """Merge named overrides while allowing maps for rosters, kwargs and per-phase settings."""
    settings = deepcopy(base)
    for key, value in overrides.items():
        if key not in settings:
            raise ValueError(f"Unknown study configuration key {key!r}")
        old = settings[key]
        settings[key] = (merge_settings(old, value) if isinstance(old, dict) and isinstance(value, dict)
                         and old and key not in {"board", "fixed_overrides", "extra_opponents",
                                                 "target_sac", "cma_options", "actor_optimizer_kwargs",
                                                 "critic_optimizer_kwargs"} else deepcopy(value))
    return settings


def study_config(model, options=None):
    defaults = dict(seeds=[36, 13, 11], domains=DOMAINS, routes=ROUTES, model=MODEL_DEFAULTS[model],
                    source_progress=SOURCE_CMA_ES if model == "Dragonchess_CMAES" else SOURCE_NO_EA,
                    target_progress=ADAPTATION, adapt_from=None, sac=SAC, target_sac={},
                    evolution=EVOLUTION if model == "Dragonchess_CMAES" else None,
                    evaluation=EVALUATION, train_opening_plies=2, encoding_cache_size=64, threads=1,
                    device="cpu", output_root="outputs", results_root="results", save_training_games=False,
                    critic_init_std=.001)
    return merge_settings(defaults, options or {})


def smoke_config(model, cfg):
    cfg = deepcopy(cfg)
    cfg.update(source_progress=[0, 1], target_progress=[0, 1], adapt_from=[1],
               encoding_cache_size=24, device="cpu")
    cfg["sac"].update(critic_warmup=0, updates_per_round=1, batch_size=2)
    cfg["target_sac"] = {}
    cfg["evaluation"].update(games_per_opponent=2, uct_rollouts=2, bootstrap_repetitions=20)
    if model == "Dragonchess_CMAES":
        cfg["evolution"].update(population=4, elites=2, swiss_rounds=1, episodes_per_generation=2)
    elif "width" in cfg["model"]:
        cfg["model"]["width"] = 16
        if "depth" in cfg["model"]:
            cfg["model"]["depth"] = 1
        if model == "Go_Adversary":
            cfg["model"].update(global_width=4, global_blocks=[0], head_width=8)
        elif model == "Polygames":
            cfg["model"]["convolution"].update(nnsize=1, nb_layers_per_net=2, nb_nets=1)
        elif model == "Ludii_Hyper_Agents":
            cfg["model"]["forest_trees"] = 3
    return cfg


def validate_cfg(model, cfg, levels, arms, seeds):
    def milestones(key):
        values = cfg[key]
        if not values or values[0] != 0 or any(type(x) is not int for x in values) or sorted(set(values)) != values:
            raise ValueError(f"{key} must start at 0 and strictly increase")
        return values

    source, target = milestones("source_progress"), milestones("target_progress")
    selected = cfg["adapt_from"] if cfg["adapt_from"] is not None else source
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(source):
        raise ValueError("adapt_from must select unique milestones from source_progress")
    for options in (cfg["sac"], merge_settings(cfg["sac"], cfg["target_sac"])):
        for key in ("actor_optimizer", "critic_optimizer"):
            if options[key] not in ("Adam", "AdamW", "SGD"):
                raise ValueError(f"{key} must be Adam, AdamW or SGD")
    if any(type(x) is not int or x < 1 for x in (cfg["threads"], cfg["encoding_cache_size"])):
        raise ValueError("threads and encoding_cache_size must be positive integers")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError("Choose distinct nonnegative study seeds")
    if not set(arms) <= set(ARMS) or not set(levels) <= cfg["routes"].keys():
        raise ValueError("Unknown route or arm")
    ev = cfg["evaluation"]
    n = ev["games_per_opponent"]
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("games_per_opponent must be positive and even")
    if not ev["controls"] or not set(ev["controls"]) <= {"Random", "UCT"} or len(set(ev["controls"])) != len(ev["controls"]):
        raise ValueError("Use unique controls from Random, UCT")
    for key in ("uct_depth", "uct_rollouts"):
        if type(ev[key]) is not int or ev[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not isfinite(ev["uct_exploration"]) or ev["uct_exploration"] < 0:
        raise ValueError("UCT exploration coefficient must be finite and nonnegative")
    if (not 0 < ev["confidence"] < 1 or not 0 <= ev["threshold"] <= 1 or
            type(ev["bootstrap_repetitions"]) is not int or ev["bootstrap_repetitions"] < 0 or
            type(ev["opening_plies"]) is not int or ev["opening_plies"] < 0):
        raise ValueError("Invalid evaluation confidence, threshold, opening or bootstrap option")
    if not isfinite(cfg["critic_init_std"]) or cfg["critic_init_std"] <= 0:
        raise ValueError("critic_init_std must be finite and positive")
    evo = cfg["evolution"]
    if (model == "Dragonchess_CMAES") != (evo is not None):
        raise ValueError("Only Dragonfish uses the original evolutionary algorithm")
    if evo and (evo["population"] < 4 or evo["population"] % 2 or not 1 <= evo["elites"] <= evo["population"] // 2
                or evo["games_per_pair"] < 2 or evo["games_per_pair"] % 2 or evo["swiss_rounds"] < 1
                or evo["episodes_per_generation"] < 1 or not evo["sigma"] > 0):
        raise ValueError("Invalid CMA-ES and Swiss budget")
    for level in levels:
        r = cfg["routes"][level]
        for name in {r["target"], r["same-family"], r["cross-family"]}:
            if name not in cfg["domains"] or not cfg["domains"][name]["max_plies"] > 0:
                raise ValueError(f"Unknown domain or invalid move limit: {name}")
    return selected, target
