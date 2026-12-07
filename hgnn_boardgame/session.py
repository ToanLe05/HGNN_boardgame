"""Game-independent agent session and model/optimizer construction."""
from dataclasses import dataclass, field
import torch
from .models import GeneralBoardAgent


@dataclass
class TrainingSession:
    config: object
    agent: GeneralBoardAgent
    optimizer: torch.optim.Optimizer
    H: torch.Tensor | None = None  # Optional adapter-provided initial graph.
    completed_games: int = 0
    policy_version: int = 0
    control_statistics: dict = field(default_factory=dict)


def create_session(config, *, node_features_dim, action_features_dim,
                   num_nodes=None, H=None, device="cpu"):
    """Adapters supply feature dimensions, node count and optional initial H."""
    agent = GeneralBoardAgent(node_features_dim, config.hidden_dim, action_features_dim,
        num_nodes=num_nodes, num_hyperedges=config.num_evolved_hyperedges,
        hgnn_depth=config.hgnn_depth, policy_hidden_dims=config.policy_hidden_dims,
        value_hidden_dims=config.value_hidden_dims, dnn_activation=config.dnn_activation,
        hgnn_normalization=getattr(config, 'hgnn_normalization', 'mean'),
        node_pooling=getattr(config, 'node_pooling', 'all')).to(device)
    agent.eval()
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
    return TrainingSession(config, agent, optimizer, None if H is None else H.to(device))
