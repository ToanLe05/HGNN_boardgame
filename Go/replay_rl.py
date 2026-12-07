"""Shared SAC adapter; transitions go between the SAME player's turns."""
from functools import lru_cache
import torch
from hgnn_boardgame.configuration import network_config
from hgnn_boardgame.replay_rl import ReplayBuffer as BaseBuffer, DiscreteSAC as BaseSAC
from hgnn_boardgame.storage import atomic_torch_save
from .rules import restore, REPRESENTATION_VERSION
from .environment import GoEnvironment
from .policy import forward as tensor_forward
from .checkpoints import metadata, validate

snapshot = lambda board: board.snapshot()


@lru_cache(maxsize=128)
def _encode(serialized):
    import json
    return GoEnvironment(restore(json.loads(serialized))).observe()


def encode(observation):
    import json
    return _encode(json.dumps(observation,sort_keys=True,separators=(',',':')))


def forward(agent, observation):
    return tensor_forward(agent, encode(observation))


def distribution(agent, observation, config, *, training=False):
    logits, value = forward(agent, observation)
    if not len(logits):
        raise ValueError('Terminal state has no policy distribution')
    logp = logits.log_softmax(0)
    return logp.exp(), logp, value, torch.ones_like(logits, dtype=torch.bool)


class ReplayBuffer(BaseBuffer):
    def __init__(self, capacity=4096, seed=1729, expected_settings=None):
        self.expected_settings=expected_settings
        super().__init__(lambda obs: encode(obs)['moves'], capacity=capacity, seed=seed,
                         game='Go', restore=restore)

    def add_episode(self, rows):
        for row in rows:
            current = restore(row['obs'])
            if self.expected_settings is not None and (current.size,current.komi)!=self.expected_settings:
                raise ValueError('Replay board size/komi does not match this learner')
            if row.get('perspective') != 'same_player_turns':
                raise ValueError('Replay must use same-player transitions')
            if row['done']:
                final = restore(row['terminal'])
                outcome = final.outcome()
                if outcome is None:
                    raise ValueError('Unfinished game cannot enter replay')
                expected = 0 if outcome.winner is None else 1 if outcome.winner == current.turn else -1
                if row['reward'] != expected:
                    raise ValueError('Incorrect terminal reward perspective')
                end = final
            else:
                end = restore(row['next'])
                if end.turn != current.turn or end.outcome() is not None or row['reward'] != 0:
                    raise ValueError('Invalid same-player successor')
            if (end.root != current.root or
                    end.moves[:len(current.moves)+1] != (*current.moves,row['action']) or
                    len(end.moves)-len(current.moves) not in (1,2)):
                raise ValueError('Discontinuous replay history')
        super().add_episode(rows)

    def load(self, path):
        import gzip, json
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = json.load(stream)
        # Validate into a temporary buffer, leaving existing replay intact on error.
        temporary = ReplayBuffer(capacity=self.rows.maxlen,expected_settings=self.expected_settings)
        if rows: temporary.add_episode(rows)
        self.rows.clear()
        self.rows.extend(temporary.rows)


class GoSACAdapter:
    def __init__(self,config): self.settings=(config.board_size,config.komi)

    def create_buffer(self,seed): return ReplayBuffer(seed=seed,expected_settings=self.settings)
    action_names = staticmethod(lambda observation: encode(observation)['moves'])
    forward = staticmethod(forward)
    distribution = staticmethod(distribution)
    accepts_transition = staticmethod(lambda row: row.get('perspective') == 'same_player_turns')


class DiscreteSAC(BaseSAC):
    def __init__(self, session, seed=1729, gamma=.99, alpha=.02, prior_weight=.2):
        super().__init__(session, GoSACAdapter(session.config), seed, gamma, alpha, prior_weight)

    def save(self, path):
        payload = {name: getattr(self, name).state_dict() for name in
                   ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer')}
        payload.update(sac_training=self.training_state(), metadata=metadata(), algorithm='go-same-player-sac-v1',
            game_config=dict(board_size=self.session.config.board_size,komi=self.session.config.komi),
            network_config=self.actor.network_config, updates=self.updates,
            completed_games=self.session.completed_games, policy_version=self.session.policy_version,
            gamma=self.gamma, alpha=self.alpha, prior_weight=self.prior_weight,
            replay_rng=self.buffer.rng.getstate(), torch_rng=torch.get_rng_state(),
            evolved_topologies={n: getattr(self,n).hgnn1.use_evolved_topology
                                for n in ('actor','reference','q1','q2','t1','t2')})
        atomic_torch_save(payload, path)

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        from .session import create_session
        from .config import TrainingConfig
        payload = torch.load(path, weights_only=True, map_location=device)
        validate(payload)
        if payload['algorithm'] != 'go-same-player-sac-v1':
            raise ValueError('Incompatible SAC algorithm')
        learner = cls(create_session(TrainingConfig(**payload['game_config'], **network_config(payload['network_config'])), device=device),
                      gamma=payload['gamma'], alpha=payload['alpha'], prior_weight=payload['prior_weight'])
        for name in ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer'):
            getattr(learner,name).load_state_dict(payload[name])
        for name, flag in payload['evolved_topologies'].items():
            getattr(learner,name).hgnn1.use_evolved_topology = flag
        learner.restore_training_state(payload)
        learner.session.completed_games = payload['completed_games']
        learner.session.policy_version = payload['policy_version']
        learner.buffer.rng.setstate(payload['replay_rng'])
        torch.set_rng_state(payload['torch_rng'].cpu())
        return learner
