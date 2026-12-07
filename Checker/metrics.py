"""Shared validation, fixed-opponent and transfer metrics for Checker."""
from hgnn_boardgame.metrics import (LearningCurve, curve_metrics, compare_transfer,
                                    forgetting_metrics, write_report)
from hgnn_boardgame.game_metrics import (create_evaluator as _create, validation_metrics as _validation,
                                         train_with_metrics, main as _main)


def create_evaluator(opponents, **kwargs):
    return _create('Checker', opponents, **kwargs)


def validation_metrics(agent, samples):
    return _validation('Checker', agent, samples)


if __name__ == '__main__':
    _main('Checker')
