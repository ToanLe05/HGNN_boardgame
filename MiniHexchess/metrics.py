"""Standard evaluation bridge for MiniHexchess."""
from hgnn_boardgame.game_metrics import create_evaluator as _create, validation_metrics as _validation, main as _main
from hgnn_boardgame.metrics import *
from hgnn_boardgame.game_metrics import train_with_metrics

def create_evaluator(opponents, **kwargs):
    return _create('MiniHexchess', opponents, **kwargs)

def validation_metrics(agent, samples):
    return _validation('MiniHexchess', agent, samples)

if __name__ == '__main__':
    _main('MiniHexchess')
