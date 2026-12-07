"""Native Go dimensions bound to the shared HGNN session."""
from hgnn_boardgame.session import TrainingSession, create_session as create_agent_session
from .config import TrainingConfig
from .encoding import STATE_FEATURE_DIM
from .actions import ACTION_FEATURE_DIM
from .hypergraphs import create_go_hyperedges
from .rules import Board

def create_session(config=None, device='cpu'):
    config = config or TrainingConfig()
    return create_agent_session(config, node_features_dim=STATE_FEATURE_DIM,
        action_features_dim=ACTION_FEATURE_DIM, num_nodes=config.board_size**2,
        H=create_go_hyperedges(Board(size=config.board_size,komi=config.komi)), device=device)
