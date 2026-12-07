"""Reusable complete-episode replay and discrete SAC with an injected game adapter.

Adapter provides create_buffer, action_names, forward, distribution and
accepts_transition. Observation formats and action rules belong to the game.
"""
import copy
import gzip
import json
import random
import math
import time
from collections import deque
from pathlib import Path
from uuid import uuid4
from .replay_details import ReplayDetails
from .replay_timing import normalize_replay_timing
import torch
import torch.nn.functional as F


class ReplayBuffer:
    """Bounded FIFO for complete episodes; action encoding is adapter supplied."""
    def __init__(self, action_names, capacity=4096, seed=20261014, *, game=None, restore=None):
        if (game is None) != (restore is None):
            raise ValueError('Replay metadata requires both game and restore')
        self.details = ReplayDetails(game, restore) if game is not None else None
        self.action_names = action_names
        self.rows = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def __len__(self): return len(self.rows)

    def add_episode(self, rows):
        # Commit only complete games, never invent terminal rewards for interrupted games.
        if not rows or not rows[-1]['done']:
            raise ValueError('Only complete episodes can enter replay')
        for row in rows:
            if row['done'] != (row['next'] is None):
                raise ValueError('Terminal/next observation mismatch')
            if row['action'] not in self.action_names(row['obs']):
                raise ValueError('Action absent from legal candidates')
        if self.details is not None:
            rows = self.details.enrich(rows)
        timed_rows = [normalize_replay_timing(row) for row in rows]
        self.rows.extend(copy.deepcopy(timed_rows))

    def sample(self, n): return self.rng.sample(list(self.rows), min(n, len(self.rows)))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
        try:
            with gzip.open(temporary, 'wt', encoding='utf-8') as stream:
                json.dump(list(self.rows), stream, separators=(',', ':'))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = json.load(stream)
        if self.details is not None and rows:
            candidate = ReplayBuffer(self.action_names, capacity=self.rows.maxlen)
            candidate.details = self.details
            candidate.add_episode(rows)
            rows = candidate.rows
        else:
            rows = [normalize_replay_timing(row) for row in rows]
        self.rows.clear()
        self.rows.extend(rows)


def reset_linear_critic(policy_head):
    torch.nn.init.kaiming_uniform_(policy_head[0].weight, a=math.sqrt(5))
    torch.nn.init.zeros_(policy_head[0].bias)
    torch.nn.init.zeros_(policy_head[-1].weight)
    torch.nn.init.zeros_(policy_head[-1].bias)


class DiscreteSAC:
    def __init__(self, session, adapter, seed=20261014, gamma=.99, alpha=.02, prior_weight=.2):
        self.adapter = adapter
        self.session = session
        self.actor = session.agent
        self.reference = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.q1 = copy.deepcopy(self.actor)
        self.q2 = copy.deepcopy(self.actor)
        # Start Q near zero, not with the arbitrary scale of supervised logits.
        for q in (self.q1, self.q2):
            if hasattr(q, 'reset_sac_critic'):
                q.reset_sac_critic()
            else:
                reset_linear_critic(q.policy_head)
        self.t1 = copy.deepcopy(self.q1).eval().requires_grad_(False)
        self.t2 = copy.deepcopy(self.q2).eval().requires_grad_(False)
        self.q_optimizer = torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()), lr=3e-4)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.session.optimizer = self.actor_optimizer
        self.buffer = adapter.create_buffer(seed=seed)
        self.gamma, self.alpha, self.prior_weight = gamma, alpha, prior_weight
        self.updates = 0
        self.environment_steps = 0
        self.training_seconds = 0.
        self.collected_games = 0
        self.actor_updates = 0
        self.critic_warmup = getattr(session.config, 'sac_critic_warmup', 32)
        self.min_actor_updates = getattr(session.config, 'sac_min_actor_updates', 32)

    def training_state(self):
        return dict(critic_updates=self.updates, actor_updates=self.actor_updates,
                    critic_warmup=self.critic_warmup, min_actor_updates=self.min_actor_updates,
                    environment_steps=self.environment_steps, training_seconds=self.training_seconds,
                    collected_games=self.collected_games)

    def record_collection(self, game):
        """Count every applied action, including opponent moves and truncations."""
        steps=game.get('environment_steps',len(game.get('moves',[])))
        seconds=game.get('elapsed_seconds',game.get('seconds',0.))
        if type(steps)is not int or steps<0 or not math.isfinite(seconds) or seconds<0:
            raise ValueError('Invalid collection telemetry')
        if self.environment_steps is not None:self.environment_steps+=steps
        if self.training_seconds is not None:self.training_seconds+=seconds
        self.collected_games+=1

    def restore_training_state(self, payload):
        state = payload.get('sac_training', {})
        # Historical checkpoints do not prove zero target environment steps.
        self.environment_steps=state.get('environment_steps')
        self.training_seconds=state.get('training_seconds')
        self.collected_games=state.get('collected_games',0)
        self.updates = state.get('critic_updates', payload.get('updates', 0))
        self.critic_warmup = state.get('critic_warmup', 32)
        self.actor_updates = state.get('actor_updates', max(0, self.updates-self.critic_warmup))
        self.min_actor_updates = state.get('min_actor_updates', self.min_actor_updates)
        if (self.updates < 0 or not 0 <= self.actor_updates <= self.updates or
                self.critic_warmup < 0 or self.min_actor_updates < 1):
            raise ValueError('Invalid SAC update counters or budget')
        self.session.config.sac_critic_warmup = self.critic_warmup
        self.session.config.sac_min_actor_updates = self.min_actor_updates

    def train_updates(self, updates=64, batch_size=16, min_actor_updates=None):
        """Honor requested updates and a lifetime actor floor on usable replay.

        The floor is per learner, not an additional floor for every game. Empty
        or rejected replay never consumes warmup or claims a successful update.
        """
        floor = self.min_actor_updates if min_actor_updates is None else min_actor_updates
        if updates < 1 or floor < 0 or batch_size < 1:
            raise ValueError('Invalid SAC update budget')
        budget = max(updates, max(0, self.critic_warmup-self.updates) +
                     max(0, floor-self.actor_updates))
        before = self.training_state()
        metrics = None
        diagnostics = []
        for _ in range(budget):
            metrics = self.update(batch_size)
            if metrics is None:
                break
            diagnostics.append(metrics)
        keys = ("q_loss", "actor_loss", "policy_entropy", "normalized_entropy", "kl_to_prior")
        summary = {k: dict(mean=sum(r[k] for r in diagnostics if k in r and (k != "actor_loss" or r.get("actor_updated", True)))/sum(k in r and (k != "actor_loss" or r.get("actor_updated", True)) for r in diagnostics),
                          min=min(r[k] for r in diagnostics if k in r and (k != "actor_loss" or r.get("actor_updated", True))), max=max(r[k] for r in diagnostics if k in r and (k != "actor_loss" or r.get("actor_updated", True))),
                          count=sum(k in r and (k != "actor_loss" or r.get("actor_updated", True)) for r in diagnostics)) for k in keys if any(k in r and (k != "actor_loss" or r.get("actor_updated", True)) for r in diagnostics)}
        return dict(metrics or {}, diagnostic_summary=summary, diagnostic_scope="per-update sampled batch; actor_loss excludes critic-only warmup", kl_direction="KL(actor || frozen_prior)", **self.training_state(), requested_updates=updates,
                    performed_updates=self.updates-before['critic_updates'],
                    performed_actor_updates=self.actor_updates-before['actor_updates'],
                    actor_budget_met=self.actor_updates >= floor,
                    replay_size=len(self.buffer))

    @torch.no_grad()
    def target(self, row):
        reward = torch.tensor(float(row['reward']), device=next(self.actor.parameters()).device)
        if row['done']:
            return reward
        p, logp, _, _ = self.adapter.distribution(self.actor, row['next'], self.session.config, training=True)
        q = torch.minimum(self.adapter.forward(self.t1, row['next'])[0], self.adapter.forward(self.t2, row['next'])[0])
        return reward + self.gamma * (p * (q - self.alpha * logp)).sum()

    def update(self, batch_size=16):
        started=time.perf_counter()
        rows = [r for r in self.buffer.sample(batch_size) if self.adapter.accepts_transition(r)]
        if not rows: return None
        self.q_optimizer.zero_grad()
        critic_losses = []
        for row in rows:
            index = self.adapter.action_names(row['obs']).index(row['action'])
            y = self.target(row)
            beta = getattr(self.session.config, 'sac_huber_beta', 1.)
            critic_losses.append(F.smooth_l1_loss(self.adapter.forward(self.q1, row['obs'])[0][index], y, beta=beta) +
                                 F.smooth_l1_loss(self.adapter.forward(self.q2, row['obs'])[0][index], y, beta=beta))
        critic_loss = torch.stack(critic_losses).mean()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()), getattr(self.session.config, 'sac_critic_grad_clip', 2.))
        self.q_optimizer.step()
        self.actor_optimizer.zero_grad()
        actor_losses = []
        # Critic warmup reduces initial untrained-Q distortion of the supervised policy.
        actor_updated = self.updates >= self.critic_warmup
        if actor_updated:
            for row in rows:
                obs = row['obs']
                p, logp, value, mask = self.adapter.distribution(self.actor, obs, self.session.config, training=True)
                with torch.no_grad():
                    q = torch.minimum(self.adapter.forward(self.q1, obs)[0], self.adapter.forward(self.q2, obs)[0])
                    prior_logits, prior_value = self.adapter.forward(self.reference, obs)
                    prior_logp = F.log_softmax(prior_logits.masked_fill(~mask, -1e9), dim=0)
                actor_losses.append((p * (self.alpha*logp - q + self.prior_weight*(logp-prior_logp))).sum()
                                    + getattr(self.session.config, 'sac_prior_value_weight', .2) * F.mse_loss(value, prior_value))
            actor_loss = torch.stack(actor_losses).mean()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), getattr(self.session.config, 'sac_actor_grad_clip', 1.))
            self.actor_optimizer.step()
            self.actor_updates += 1
            self.session.policy_version += 1
        else:
            actor_loss = torch.tensor(0.)
        with torch.no_grad():
            for q,t in ((self.q1,self.t1), (self.q2,self.t2)):
                for parameter, target in zip(q.parameters(), t.parameters()):
                    target.lerp_(parameter, getattr(self.session.config, 'sac_target_tau', .01))
        self.updates += 1
        self.actor.eval()
        entropies=[];normalized=[];kls=[]
        with torch.no_grad():
            for row in rows:
                p, logp, _, mask = self.adapter.distribution(self.actor, row['obs'], self.session.config, training=True)
                prior_logits, _ = self.adapter.forward(self.reference, row['obs'])
                prior_logp = F.log_softmax(prior_logits.masked_fill(~mask, -1e9), dim=0)
                entropy = -(p * logp).sum().item();choices=int(mask.sum())
                entropies.append(entropy);normalized.append(entropy/math.log(choices) if choices>1 else 0.)
                kls.append(max(0., (p * (logp-prior_logp)).sum().item()))
        entropy=sum(entropies)/len(rows)
        if self.training_seconds is not None:self.training_seconds+=time.perf_counter()-started
        return dict(q_loss=critic_loss.item(), actor_loss=actor_loss.item(), updates=self.updates,
                    actor_updated=actor_updated, **self.training_state(),
                    policy_entropy=entropy,
                    normalized_entropy=sum(normalized)/len(rows),
                    kl_to_prior=sum(kls)/len(rows))  # Mean over the sampled batch, not the full replay.

