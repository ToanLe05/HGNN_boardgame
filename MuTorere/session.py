"""Construct an Agent session using the MuTorere representation."""
from hgnn_boardgame.session import TrainingSession, create_session as create_agent_session
from .actions import ACTION_FEATURE_DIM
from .encoding import STATE_FEATURE_DIM
from .config import TrainingConfig
from .hypergraphs import create_mu_torere_hyperedges


def create_session(config=None, device="cpu"):
    config = config if config is not None else TrainingConfig()
    return create_agent_session(config, node_features_dim=STATE_FEATURE_DIM,
        action_features_dim=ACTION_FEATURE_DIM, num_nodes=9,
        H=create_mu_torere_hyperedges(), device=device)
