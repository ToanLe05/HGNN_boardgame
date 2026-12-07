"""Off-policy discrete SAC on variable legal-action sets, with a frozen policy prior."""
import copy
import gzip
import json
from functools import lru_cache
import chess
import torch
import torch.nn.functional as F
from .actions import legal_candidates, encode_candidates, CLAIM_DRAW
from .encoding import board_to_tensor
from .hypergraphs import create_chess_hyperedges
from .policy import claim_policy_mask
from . import rules
import warnings
from hgnn_boardgame.replay_rl import (DiscreteSAC as AgentDiscreteSAC,
                                      ReplayBuffer as AgentReplayBuffer)
from hgnn_boardgame.replay_timing import normalize_replay_timing


def snapshot(board):
    return {'fen': board.root().fen(), 'moves': [m.uci() for m in board.move_stack]}


def restore(observation):
    board = chess.Board(observation['fen'])
    for move in observation['moves']:
        board.push_uci(move)
    return board


@lru_cache(maxsize=256)
def _encode(fen, moves):
    board = restore({'fen': fen, 'moves': moves})
    actions = legal_candidates(board)
    return (board_to_tensor(board), create_chess_hyperedges(board),
            encode_candidates(board, actions),
            [m if m == CLAIM_DRAW else m.uci() for m in actions])


def encode(observation):
    return _encode(observation['fen'], tuple(observation['moves']))


def forward(agent, observation):
    state, H, candidates, names = encode(observation)
    device = next(agent.parameters()).device
    return agent(state.to(device), H.to(device), {k: v.to(device) for k,v in candidates.items()})


def distribution(agent, observation, config, *, training=False):
    logits, value = forward(agent, observation)
    mask = claim_policy_mask(logits, value, encode(observation)[2], config, training=training)
    logp = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=0)
    return logp.exp(), logp, value, mask


class ReplayBuffer(AgentReplayBuffer):
    """Chess replay: root FEN + UCI history and historical draw-rule filtering."""
    def __init__(self, capacity=4096, seed=20261014):
        super().__init__(lambda observation: encode(observation)[3], capacity=capacity, seed=seed)

    def load(self, path, *, require_no_claims=True):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = json.load(stream)
        if require_no_claims:
            original = len(rows)
            rows = [r for r in rows if r.get("training_claims_allowed") is False
                    and r["action"] != CLAIM_DRAW]
            if len(rows) != original:
                print(f"Discarded {original-len(rows)} replay rows from older draw-claim rules")
        rows = [normalize_replay_timing(row) for row in rows]
        self.rows.clear()
        self.rows.extend(rows)


class ChessSACAdapter:
    @staticmethod
    def create_buffer(seed):
        return ReplayBuffer(seed=seed)

    @staticmethod
    def action_names(observation):
        return encode(observation)[3]

    @staticmethod
    def forward(agent, observation):
        return forward(agent, observation)

    @staticmethod
    def distribution(agent, observation, config, *, training=False):
        return distribution(agent, observation, config, training=training)

    @staticmethod
    def accepts_transition(row):
        return row['action'] != CLAIM_DRAW


class DiscreteSAC(AgentDiscreteSAC):
    """Bind reusable SAC learning to chess encoding and checkpoint metadata."""
    def __init__(self, session, seed=20261014, gamma=.99, alpha=.02, prior_weight=.2):
        super().__init__(session, ChessSACAdapter(), seed, gamma, alpha, prior_weight)

    def save(self, path):
        payload = {name: getattr(self, name).state_dict() for name in
                   ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer')}
        payload['sac_training'] = self.training_state()
        payload['network_config'] = self.actor.network_config
        payload['control_statistics'] = copy.deepcopy(self.session.control_statistics)
        payload['representation_version'] = rules.REPRESENTATION_VERSION
        payload['draw_claims_enabled'] = rules.DRAW_CLAIMS_ENABLED
        payload['evolved_topologies'] = {name: getattr(self, name).hgnn1.use_evolved_topology
                                        for name in ('actor','reference','q1','q2','t1','t2')}
        payload.update(updates=self.updates, completed_games=self.session.completed_games,
                       claim_min_probability=self.session.config.claim_min_probability,
                       claim_max_value=self.session.config.claim_max_value, policy_version=self.session.policy_version, gamma=self.gamma, alpha=self.alpha,
                       prior_weight=self.prior_weight, replay_rng=self.buffer.rng.getstate(),
                       torch_rng=torch.get_rng_state(), algorithm='discrete_sac_with_frozen_prior_v1')
        from .checkpoints import atomic_torch_save
        atomic_torch_save(payload, path)

    def load(self, path):
        payload = torch.load(path, map_location=next(self.actor.parameters()).device, weights_only=True)
        if payload['algorithm'] != 'discrete_sac_with_frozen_prior_v1':
            raise ValueError('Incompatible RL state')
        from .checkpoints import checkpoint_network_config
        if checkpoint_network_config(payload, 'actor') != self.actor.network_config:
            raise ValueError('SAC architecture mismatch; use DiscreteSAC.from_checkpoint(path)')
        if payload.get('representation_version') != rules.REPRESENTATION_VERSION:
            warnings.warn('SAC weights use a different graph version; this is a warm start, not an exact resume', RuntimeWarning)
        for name in ('actor','reference','q1','q2','t1','t2'):
            getattr(self, name).hgnn1.use_evolved_topology = payload.get('evolved_topologies', {}).get(name, False)
        for name in ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer'):
            getattr(self, name).load_state_dict(payload[name])
        for name in ('updates','gamma','alpha','prior_weight'): setattr(self,name,payload[name])
        self.session.completed_games = payload.get("completed_games", 0)
        self.session.config.claim_min_probability = payload.get("claim_min_probability", .8)
        self.session.config.claim_max_value = payload.get("claim_max_value", .5)
        self.session.policy_version = payload.get("policy_version", 0)
        self.session.control_statistics = copy.deepcopy(payload.get('control_statistics', {}))
        self.restore_training_state(payload)
        self.buffer.rng.setstate(payload['replay_rng'])
        torch.set_rng_state(payload['torch_rng'].cpu())

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        from .config import TrainingConfig
        from .session import create_session
        from .checkpoints import checkpoint_network_config
        payload = torch.load(path, map_location='cpu', weights_only=True)
        learner = cls(create_session(TrainingConfig(**checkpoint_network_config(payload, 'actor')), device=device))
        learner.load(path)
        return learner
