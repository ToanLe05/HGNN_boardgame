"""Native Shogi dimensions bound to the shared HGNN session."""
from hgnn_boardgame.session import TrainingSession, create_session as create_agent_session
from .config import TrainingConfig
from .encoding import STATE_FEATURE_DIM
from .actions import ACTION_FEATURE_DIM
from .hypergraphs import create_shogi_hyperedges

def create_session(config=None, device='cpu'):
    config = config or TrainingConfig()
    return create_agent_session(config, node_features_dim=STATE_FEATURE_DIM,
        action_features_dim=ACTION_FEATURE_DIM, num_nodes=95,
        H=create_shogi_hyperedges(), device=device)
