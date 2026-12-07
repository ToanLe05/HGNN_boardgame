"""Lưu/nạp model, optimizer và tiến độ học."""
from pathlib import Path
import torch
from hgnn_boardgame.configuration import network_config
from . import rules
import warnings
import copy
from dataclasses import replace
from .encoding import STATE_FEATURE_DIM, FEATURE_NAMES
from hgnn_boardgame.storage import atomic_torch_save

def save_checkpoint(session, path=None):
    if path is None:
        path = session.config.checkpoint_path

    if session.agent.network_config != session.config.network_config():
        raise ValueError('Config does not describe the live agent architecture')
    checkpoint = {
        "checkpoint_schema": 2,
        "network_config": session.config.network_config(),
        "model_structure": {"class": "GeneralBoardAgent", "nodes": 64,
                            "node_features": STATE_FEATURE_DIM, "action_features": 13,
                            "hgnn_activation": "relu", "aggregation": session.config.hgnn_normalization,
                            "node_pooling": session.config.node_pooling,
                            "residual_connections": True, "value_output": "tanh"},
        "control_statistics": copy.deepcopy(session.control_statistics),
        "architecture_version": 3,
        "representation_version": rules.REPRESENTATION_VERSION,
        "draw_claims_enabled": rules.DRAW_CLAIMS_ENABLED,
        "use_evolved_topology": session.agent.hgnn1.use_evolved_topology,
        "claim_min_probability": session.config.claim_min_probability,
        "claim_max_value": session.config.claim_max_value,
        "model_state_dict": session.agent.state_dict(),
        "optimizer_state_dict": session.optimizer.state_dict(),
        "completed_games": session.completed_games,
        "policy_version": session.policy_version,
        "state_feature_dim": STATE_FEATURE_DIM,
        "feature_names": FEATURE_NAMES
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(checkpoint, path)
    print(f"Saved: {path}")


def checkpoint_network_config(payload, state_key='model_state_dict'):
    if 'network_config' in payload:
        return network_config(payload['network_config'])
    # Legacy v3 has exactly two HGNN layers and one policy hidden layer.
    state = payload[state_key]
    width = state['hgnn1.linear.weight'].shape[0]
    return dict(hidden_dim=width, hgnn_depth=2,
                num_evolved_hyperedges=state['hgnn1.incidence'].shape[1],
                policy_hidden_dims=[width], value_hidden_dims=[], dnn_activation='relu',
                hgnn_normalization='mean', node_pooling='all')


def session_from_checkpoint(path, device='cpu'):
    """Rebuild the complete actor architecture; no manually guessed dimensions."""
    from .session import create_session
    session = create_session(device=device)
    load_checkpoint(session, path)
    return session


def load_checkpoint(session, path=None):

    if path is None:
        path = session.config.checkpoint_path

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    saved_dim = checkpoint.get("state_feature_dim", 13)

    if saved_dim != STATE_FEATURE_DIM:
        raise ValueError(
            f"Checkpoint has {saved_dim} features, "
            f"but current encoder has {STATE_FEATURE_DIM}"
        )

    if checkpoint.get("architecture_version") != 3:
        raise ValueError("Incompatible checkpoint: candidate policy requires architecture version 3")

    if checkpoint.get("representation_version") != rules.REPRESENTATION_VERSION:
        warnings.warn("Loading legacy weights with a changed hypergraph; historical scores do not apply", RuntimeWarning)

    from .session import create_session
    config = replace(session.config, **checkpoint_network_config(checkpoint))
    restored = create_session(config, device=next(session.agent.parameters()).device)
    restored.agent.load_state_dict(
        checkpoint["model_state_dict"]
    )
    restored.agent.hgnn1.use_evolved_topology = checkpoint.get("use_evolved_topology", False)

    restored.optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )
    # Commit only after structure, weights and optimizer have all loaded successfully.
    session.agent, session.optimizer, session.config, session.H = (
        restored.agent, restored.optimizer, restored.config, restored.H)
    session.control_statistics = copy.deepcopy(checkpoint.get('control_statistics', {}))

    session.config.claim_min_probability = checkpoint.get("claim_min_probability", 0.8)
    session.config.claim_max_value = checkpoint.get("claim_max_value", 0.5)
    session.policy_version = checkpoint.get("policy_version", 0)
    session.completed_games = checkpoint.get("completed_games", 0)
    session.agent.eval()

    print(f"Loaded checkpoint: {path}")
