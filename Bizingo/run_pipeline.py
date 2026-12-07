"""Run the shared experiment pipeline for Bizingo."""
from Experiments.runner import run_game
def run(config=None, **kwargs):
    return run_game('Bizingo', config, **kwargs)
if __name__ == '__main__':
    from Experiments.cli import main
    main('Bizingo')
