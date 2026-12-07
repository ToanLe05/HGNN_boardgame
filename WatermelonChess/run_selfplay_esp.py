"""Train or test WatermelonChess with the shared self-play and modular ESP pipeline."""
if __package__ in (None, ''):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Experiments.selfplay_esp import duel, main, run_game

GAME = 'WatermelonChess'
CYCLES = 2


def run(overrides=None, *, cycles=CYCLES, **options):
    return run_game(GAME, overrides, cycles=cycles, **options)


def test(agent, **options):
    return duel(GAME, agent, **options)


if __name__ == '__main__':
    main(GAME, cycles=CYCLES)
