"""Batched discrete SAC on legal actions with a stable seat bootstrapping sign."""

from collections import deque
from dataclasses import dataclass
import random

import torch
from torch.nn import functional as F

from .model import new_actor, pack, sum_by
from .play import ADAPTATION, choose_index, greedy_index, result_for
from .protocol import rng


@dataclass(frozen=True)
class Transition:
    observation: object
    choice: int
    reward: float
    successor: object | None
    sign: int


def signed_bootstrap(reward, sign, soft_value, gamma):
    return reward + gamma * sign * soft_value


def distribution(logits, batch):
    boards = batch.candidate_board
    maximum = logits.new_full((len(batch.public),), -torch.inf)
    maximum.scatter_reduce_(0, boards, logits.detach(), reduce="amax")
    shifted = logits - maximum[boards]
    logp = shifted - sum_by(shifted.exp(), boards, len(maximum)).log()[boards]
    return logp.exp(), logp


class SAC:
    def __init__(self, actor, settings, seed):
        self.actor = actor.eval().requires_grad_(True)
        self.settings = settings
        self.device = next(actor.parameters()).device
        config = actor.config
        self.q1, self.q2 = (new_actor(seed=seed ^ salt, device=self.device, **config)
                           for salt in (0x198, 0x3C7))
        self.t1, self.t2 = (new_actor(seed=0, device=self.device, **config).eval().requires_grad_(False)
                           for _ in range(2))
        for target, critic in ((self.t1, self.q1), (self.t2, self.q2)):
            target.load_state_dict(critic.state_dict())
        self.q_parameters = list(self.q1.parameters()) + list(self.q2.parameters())
        self.critic_optimizer = torch.optim.Adam(self.q_parameters, lr=settings.critic_lr)
        self.policy_optimizer = torch.optim.Adam(actor.parameters(), lr=settings.sac_lr)
        self.buffer = deque(maxlen=settings.replay_capacity)
        self.random = random.Random(seed)
        self.collected = 0

    def record(self, row, meter):
        meter.counts["replay_transitions_added"] += 1
        if len(self.buffer) == self.buffer.maxlen:
            meter.counts["replay_transitions_evicted"] += 1
        self.buffer.append(row)
        self.collected += 1
        if (len(self.buffer) >= max(self.settings.warmup, self.settings.batch_size)
                and self.collected % self.settings.update_every == 0):
            self.update(meter)

    def update(self, meter):
        s = self.settings
        rows = self.random.sample(list(self.buffer), s.batch_size)
        meter.counts["replay_transitions_sampled"] += len(rows)
        batch = pack([row.observation for row in rows], self.actor.encoder).to(self.device)
        reward = torch.tensor([row.reward for row in rows], device=self.device)
        actions = torch.tensor([offset + row.choice for offset, row in zip(batch.action_offsets, rows)],
                               device=self.device)
        following = [i for i, row in enumerate(rows) if row.successor is not None]
        with torch.no_grad():
            target = reward.clone()
            if following:
                after = pack([rows[i].successor for i in following], self.actor.encoder).to(self.device)
                prob, logp = distribution(self.actor(after), after)
                minimum = torch.minimum(self.t1(after), self.t2(after))
                values = sum_by(prob * (minimum - s.alpha * logp), after.candidate_board, len(following))
                signs = torch.tensor([rows[i].sign for i in following], device=self.device)
                target[following] = signed_bootstrap(reward[following], signs, values, s.gamma)
                meter.counts["actor_forwards_training"] += 1
                meter.counts["critic_forwards"] += 2
        self.critic_optimizer.zero_grad(set_to_none=True)
        q1, q2 = self.q1(batch), self.q2(batch)
        loss = F.smooth_l1_loss(q1[actions], target) + F.smooth_l1_loss(q2[actions], target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_parameters, 2.)
        self.critic_optimizer.step()

        self.policy_optimizer.zero_grad(set_to_none=True)
        prob, logp = distribution(self.actor(batch), batch)
        with torch.no_grad():
            minimum = torch.minimum(self.q1(batch), self.q2(batch))
        objective = sum_by(prob * (s.alpha * logp - minimum), batch.candidate_board, len(rows)).mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
        self.policy_optimizer.step()
        with torch.no_grad():
            for critic, target_net in ((self.q1, self.t1), (self.q2, self.t2)):
                for online, stable in zip(critic.parameters(), target_net.parameters(), strict=True):
                    stable.lerp_(online, s.tau)
        meter.counts["gradient_updates"] += 1
        meter.counts["actor_updates"] += 1
        meter.counts["critic_updates"] += 1
        meter.counts["actor_forwards_training"] += 1
        meter.counts["critic_forwards"] += 4


class Collector:
    """Retain the current game at scheduling boundaries and record only applied moves."""

    def __init__(self, encoder, learner, settings, seed, purpose, *, self_play):
        self.env = encoder.env
        self.encoder = encoder
        self.learner = learner
        self.settings = settings
        self.seed = seed
        self.purpose = purpose
        self.self_play = self_play
        self.episode = 0
        self.position = self.encoded = None

    def step(self, meter):
        meter.before_decision()
        if self.position is None:
            self.position = self.env.start()
            self.encoded = self.encoder.encode(self.position)
            self.side = self.episode % 2 + 1
            self.opponent = ADAPTATION[(self.episode // 2) % len(ADAPTATION)]
            self.actor_rng = rng(self.settings.split, self.env.id, self.seed,
                                 self.purpose + "_sac", self.episode, self.side)
            self.bot_rng = rng(self.settings.split, self.env.id, self.seed,
                               self.purpose + "_opponent", self.episode // 2, 3 - self.side)
            meter.counts["matches_started"] += 1
        obs, decisions = self.encoded
        seat = self.position.seat
        if self.self_play or seat == self.side:
            with torch.no_grad():
                logits = self.learner.actor.score(obs)
            meter.counts["actor_forwards"] += 1
            index = choose_index(logits, self.actor_rng, explore=True)
        elif self.opponent == "uniform":
            index = self.bot_rng.randrange(len(decisions))
        else:
            index = greedy_index(self.encoder, obs, self.bot_rng)

        meter.apply(self.position, decisions[index].move)
        status = result_for(self.position, self.settings.max_moves, seat)
        if status is None:
            self.encoded = self.encoder.encode(self.position)
            successor = self.encoded[0]
            sign = 1 if self.position.seat == seat else -1
        else:
            successor, sign = None, 0
            meter.counts[f"matches_{status}"] += 1
            self.episode += 1
            self.position = self.encoded = None
        reward = {"W": 1., "L": -1.}.get(status, 0.)
        self.learner.record(Transition(obs, index, reward, successor, sign), meter)

    def close_budget(self, meter, key="budget_stop_games"):
        if self.position is not None:
            meter.counts[key] += 1
            self.position = self.encoded = None
