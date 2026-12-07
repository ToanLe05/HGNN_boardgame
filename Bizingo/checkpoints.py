"""Strict game/representation tagged checkpoints, transactional load."""
from dataclasses import replace
import torch
from hgnn_boardgame.configuration import network_config
import hashlib
from pathlib import Path
from hgnn_boardgame.storage import atomic_torch_save
from .rules import REPRESENTATION_VERSION
from .topology import TOPOLOGY_SHA256
from .encoding import FEATURE_NAMES
from .actions import ACTION_FEATURE_NAMES
from .session import create_session


def metadata():
    return dict(rules_sha256=hashlib.sha256((Path(__file__).parent/'Bizingo.lud').read_bytes()).hexdigest(), topology_sha256=TOPOLOGY_SHA256, game='bizingo', representation=REPRESENTATION_VERSION,
                node_features=list(FEATURE_NAMES), action_features=list(ACTION_FEATURE_NAMES))


def validate(payload):
    if payload.get('metadata') != metadata():
        raise ValueError('Incompatible game, rules or representation')


def save_checkpoint(session, path=None):
    if session.config.network_config() != session.agent.network_config:
        raise ValueError('Live architecture/config mismatch')
    atomic_torch_save(dict(metadata=metadata(), network_config=session.agent.network_config,
        model_state_dict=session.agent.state_dict(), optimizer_state_dict=session.optimizer.state_dict(),
        completed_games=session.completed_games, policy_version=session.policy_version,
        use_evolved_topology=session.agent.hgnn1.use_evolved_topology), path or session.config.checkpoint_path)


def load_checkpoint(session, path=None):
    payload = torch.load(path or session.config.checkpoint_path, map_location='cpu', weights_only=True)
    validate(payload)
    restored = create_session(replace(session.config, **network_config(payload['network_config'])),
                              device=next(session.agent.parameters()).device)
    restored.agent.load_state_dict(payload['model_state_dict'])
    restored.optimizer.load_state_dict(payload['optimizer_state_dict'])
    restored.agent.hgnn1.use_evolved_topology = payload['use_evolved_topology']
    session.agent, session.optimizer, session.config, session.H = (
        restored.agent, restored.optimizer, restored.config, restored.H)
    session.completed_games = payload['completed_games']
    session.policy_version = payload['policy_version']
    session.agent.eval()
    return session


def session_from_checkpoint(path, device='cpu'):
    return load_checkpoint(create_session(device=device), path)
