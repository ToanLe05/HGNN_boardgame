"""Complete configurable MiniHexchess experiment. Edit pipeline_config.json or CONFIG."""
from pathlib import Path
import json
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Experiments.config import merge
from Experiments.runner import run_game

CONFIG = json.loads(Path(__file__).with_name('pipeline_config.json').read_text(encoding='utf-8'))
# Example: CONFIG['supervised']['max_epochs'] = 50
# Example: CONFIG['evolution']['elite_count'] = 3
# All parameters are documented in Experiments/README.md.

def run(config=None):
    config = dict(config or {})
    if config.pop('game', 'MiniHexchess') != 'MiniHexchess':
        raise ValueError('Configuration belongs to another game')
    return run_game('MiniHexchess', merge(CONFIG, config or {}))

if __name__ == '__main__':
    from Experiments.cli import main
    main('MiniHexchess', defaults=CONFIG)
