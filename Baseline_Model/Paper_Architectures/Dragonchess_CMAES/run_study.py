"""Run Dragonchess_CMAES on the project's same-family, cross-family and scratch study."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from Baseline_Model.Paper_Architectures.study.protocol import study_config

# Edit these values here or pass --config to overlay a JSON configuration.
CONFIG = study_config("Dragonchess_CMAES", dict(
    seeds=[36, 13, 11], device="cpu", threads=1, encoding_cache_size=64,
    source_progress=[0, 5, 12, 25, 50], target_progress=[0, 5, 12, 25, 50],
    adapt_from=None, train_opening_plies=2, save_training_games=False,
    output_root="outputs", results_root="results", critic_init_std=.001,
    domains={
        "Hex5x5": dict(game="Hex", board=dict(size=5, swap=True), max_plies=26),
        "Hex7x7": dict(game="Hex", board=dict(size=7, swap=True), max_plies=50),
        "GameOfY7": dict(game="GameOfY", board=dict(size=7, variant="triangle", swap=False), max_plies=28),
        "Chess": dict(game="Chess", board={}, max_plies=700),
        "Xiangqi": dict(game="Xiangqi", board={}, max_plies=650),
    },
    routes={
        "level1": {"target": "Hex7x7", "same-family": "Hex5x5", "cross-family": "Chess", "fixed": "Ludii MC-GRAVE"},
        "level2": {"target": "GameOfY7", "same-family": "Hex5x5", "cross-family": "Chess", "fixed": "Ludii MC-GRAVE"},
        "level3": {"target": "Xiangqi", "same-family": "Chess", "cross-family": "Hex5x5", "fixed": "Pikafish 2026-09-06"},
    },
    model=dict(score_scale=600., piece_values=[100., 100., 320., 330., 500., 900., 0., 210., 450.],
               positional_scale=[30., 15., 18., 15., 30., 60., 40., 25., 35., 20.], scratch_gene_sigma=.04),
    sac=dict(actor_lr=1e-4, critic_lr=3e-4, actor_optimizer="Adam", critic_optimizer="Adam",
             actor_optimizer_kwargs={}, critic_optimizer_kwargs={},
             gamma=.99, entropy_alpha=.02, prior_weight=0., prior_value_weight=0., target_tau=.005,
             huber_beta=1., actor_grad_clip=5., critic_grad_clip=5., critic_warmup=8,
             min_actor_updates=1, batch_size=16, replay_capacity=20000, updates_per_round=4,
             temperature=1., freeze=[]),
    target_sac={},
    evaluation=dict(games_per_opponent=100, opening_plies=2, opening_seed_offset=1_000_003, temperature=0.,
                    controls=["Random", "UCT"], uct_rollouts=64, uct_exploration=1.4142135623730951,
                    uct_depth=128, confidence=.95, bootstrap_repetitions=2000, threshold=.5,
                    fixed_overrides={}, extra_opponents={}),
    evolution=dict(population=20, elites=10, sigma=1., swiss_rounds=50, games_per_pair=2,
                   pair_attempts=3, opening_plies=2, temperature=1., pairing_draw_score=.5,
                   fitness_draw_score=0., episodes_per_generation=50, cma_options={}),
))

if __name__ == "__main__":
    from Baseline_Model.Paper_Architectures.study.runner import main

    raise SystemExit(main("Dragonchess_CMAES", CONFIG))
