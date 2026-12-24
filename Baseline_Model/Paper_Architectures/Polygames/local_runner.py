"""Supply project tensor dimensions to the unchanged Polygames model."""

import contextlib
import importlib
import io
from pathlib import Path
import sys
from types import ModuleType


UPSTREAM = Path(__file__).resolve().parent / "upstream" / "pypolygames"
PACKAGE = "_paper_polygames"
MODEL = {"bn": True, "nnsize": 2, "nb_layers_per_net": 6, "nb_nets": 10}


class ShapeGame:
    def __init__(self, state, action):
        self.state = state
        self.action = action

    def get_feat_size(self):
        return self.state

    def get_raw_feat_size(self):
        return self.state

    def get_action_size(self):
        return self.action


def load_architecture():
    # The original package initializers import the native runtime and other models.
    # Scope the runtime substitute to this namespace, leaving upstream files intact.
    for name, path in ((PACKAGE, UPSTREAM), (f"{PACKAGE}.model_zoo", UPSTREAM / "model_zoo")):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    env = ModuleType(f"{PACKAGE}.env_creation_helpers")
    env.create_game = lambda *, game_params, **kwargs: game_params.project_shape
    sys.modules[env.__name__] = env
    unused_utils = ModuleType(f"{PACKAGE}.utils")
    sys.modules[unused_utils.__name__] = unused_utils
    model = importlib.import_module(f"{PACKAGE}.model_zoo.res_conv_conv_logit_pool_model_v2")
    params = importlib.import_module(f"{PACKAGE}.params")
    return model.ResConvConvLogitPoolModelV2, params.GameParams, params.ModelParams


Architecture, GameParams, ModelParams = load_architecture()


def build(game, state_shape, action_shape):
    game_params = GameParams(game_name=game)
    game_params.project_shape = ShapeGame(state_shape, action_shape)
    params = ModelParams(model_name=Architecture.__name__, **MODEL)
    with contextlib.redirect_stdout(io.StringIO()):
        model = Architecture(game_params, params)
    return model.eval()
