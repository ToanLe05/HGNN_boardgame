"""Chess dimensions supplied to the game-independent Agent factory."""
from hgnn_boardgame.session import TrainingSession, create_session as create_agent_session
from .config import TrainingConfig
from .encoding import STATE_FEATURE_DIM
from .actions import ACTION_FEATURE_DIM
from .hypergraphs import create_chess_hyperedges

def create_session(config=None, device='cpu'):
    return create_agent_session(config or TrainingConfig(), node_features_dim=STATE_FEATURE_DIM,
        action_features_dim=ACTION_FEATURE_DIM, num_nodes=64,
        H=create_chess_hyperedges(), device=device)
