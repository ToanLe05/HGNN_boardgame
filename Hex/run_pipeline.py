"""Run the shared experiment pipeline for Hex."""
from Experiments.runner import run_game
def run(config=None, **kwargs):
    return run_game('Hex', config, **kwargs)
if __name__ == '__main__':
    from Experiments.cli import main
    main('Hex')
