"""Run the shared experiment pipeline for Shogi."""
from Experiments.runner import run_game
def run(config=None, **kwargs):
    return run_game('Shogi', config, **kwargs)
if __name__ == '__main__':
    from Experiments.cli import main
    main('Shogi')
