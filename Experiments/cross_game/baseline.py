"""Soemers/Polygames Hex control on the same measured Ludii interactions."""

from collections import deque
from dataclasses import dataclass
import random

import jpype
import torch
from torch.nn import functional as F

from hgnn_boardgame.population import state_hash
from hgnn_boardgame.storage import atomic_torch_save
from .play import BudgetExhausted, choose_index, result_for, search

MODEL_REVISION = "eb5390e57cc38e5287bf6dcfb420308a5995d194"
BASELINE = "soemers_hex_polygames_ludii_v1"


class HexPolicy:
    def __init__(self, environment, seed, device):
        if environment.spec["family"] != "Hex":
            raise ValueError("This baseline adapter is validated only for the Hex family")
        from Baseline_Model.Paper_Architectures.Polygames.local_runner import build

        self.env = environment
        self.game = jpype.JClass("utils.LudiiGameWrapper")(environment.game)
        self.wrapper = jpype.JClass("utils.LudiiStateWrapper")
        self.state_shape = tuple(map(int, self.game.stateTensorsShape()))
        self.move_shape = tuple(map(int, self.game.moveTensorsShape()))
        if self.state_shape[1:] != self.move_shape[1:]:
            raise ValueError("Polygames convolution requires the same spatial dimensions")
        self.device = device
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = build(environment.id, self.state_shape, self.move_shape).to(device).eval()

    def observe(self, position, moves):
        wrapper = self.wrapper(self.game, position.context)
        state = torch.tensor(list(wrapper.toTensorFlat()), dtype=torch.float32).reshape(self.state_shape)
        legal = tuple(int(self.game.moveToInt(move)) for move in moves)
        if len(set(legal)) != len(legal) or set(legal) != set(map(int, wrapper.legalMoveInts())):
            raise ValueError("Lossy Polygames-to-Ludii map for a legal Hex action")
        return state, torch.tensor(legal, dtype=torch.long)

    @torch.no_grad()
    def predict(self, position, moves, meter):
        state, legal = self.observe(position, moves)
        scores = self.net(state.unsqueeze(0).to(self.device))
        meter.counts["actor_forwards"] += 1
        return scores["pi_logit"].flatten()[legal.to(self.device)], scores["v"].item()

    def play(self, position, random, meter):
        moves = position.raw_moves()
        logits, _ = self.predict(position, moves, meter)
        return moves[choose_index(logits, random)]

    def transfer(self, target, seed, *, zero_shot):
        destination = HexPolicy(target, seed, self.device)
        state_map = list(map(int, destination.game.stateTensorSourceChannels(self.game)))
        move_map = list(map(int, destination.game.moveTensorSourceChannels(self.game)))
        if len(state_map) != destination.state_shape[0] or len(move_map) != destination.move_shape[0]:
            raise ValueError("Ludii returned incomplete channel tables")
        src = self.net.state_dict()
        dst = destination.net.state_dict()
        special = {"mono.0.weight", "pi_logit.weight", "pi_logit.bias"}
        for key, weights in dst.items():
            if key not in special:
                if weights.shape != src[key].shape:
                    raise ValueError(f"Internal model width changed at {key}")
                weights.copy_(src[key])
        for key, axis, mapping in (("mono.0.weight", 1, state_map),
                                   ("pi_logit.weight", 0, move_map),
                                   ("pi_logit.bias", 0, move_map)):
            if zero_shot:
                dst[key].zero_()
            for index, source in enumerate(mapping):
                if not -1 <= source < src[key].shape[axis]:
                    raise ValueError(f"Invalid channel {source} for {key}")
                if source >= 0:
                    dst[key].select(axis, index).copy_(src[key].select(axis, source))
        destination.net.load_state_dict(dst, strict=True)
        return destination, {"state_channels": state_map, "action_channels": move_map,
                             "unmapped_channels": state_map.count(-1) + move_map.count(-1)}

    def save(self, path, **metadata):
        state = {key: val.detach().cpu() for key, val in self.net.state_dict().items()}
        digest = state_hash(state)
        atomic_torch_save({"schema": BASELINE, "revision": MODEL_REVISION, "game": self.env.id,
                           "state": state, "weights_sha256": digest, "metadata": metadata}, path)
        return digest

    @classmethod
    def load(cls, path, environment, device):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data.get("schema"), data.get("revision"), data.get("game")) != (
                BASELINE, MODEL_REVISION, environment.id):
            raise ValueError("The checkpoint does not match this Polygames Hex model")
        if state_hash(data["state"]) != data["weights_sha256"]:
            raise ValueError("Polygames weight hash mismatch")
        actor = cls(environment, 0, device)
        actor.net.load_state_dict(data["state"], strict=True)
        return actor, data


@dataclass
class Example:
    state: torch.Tensor
    legal: torch.Tensor
    target: torch.Tensor
    seat: int
    value: float = 0.


class AlphaZero:
    def __init__(self, actor, settings, seed):
        self.actor = actor
        self.settings = settings
        self.random = random.Random(seed)
        self.replay = deque(maxlen=settings.replay_capacity)
        self.optimizer = torch.optim.Adam(actor.net.parameters(), lr=1e-3)
        self.train_moves = 0

    def update(self, meter):
        samples = self.random.sample(list(self.replay), self.settings.batch_size)
        meter.counts["replay_transitions_sampled"] += len(samples)
        x = torch.stack([row.state for row in samples]).to(self.actor.device)
        values = x.new_tensor([row.value for row in samples])
        net = self.actor.net.train()
        prediction = net(x)
        logits = prediction["pi_logit"].flatten(1)
        losses = [-(row.target.to(x.device) * F.log_softmax(logits[i, row.legal.to(x.device)], dim=0)).sum()
                  for i, row in enumerate(samples)]
        loss = torch.stack(losses).mean() + F.mse_loss(prediction["v"].flatten(), values)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        net.eval()
        meter.counts["gradient_updates"] += 1
        meter.counts["actor_forwards_training"] += 1

    def run(self, meter):
        while meter.remaining:
            position = self.actor.env.start()
            episode = []
            meter.counts["matches_started"] += 1
            try:
                while result_for(position, self.settings.max_moves, 1) is None:
                    meter.before_decision()

                    def evaluator(where, moves):
                        logits, value = self.actor.predict(where, moves, meter)
                        return logits.softmax(0).tolist(), value

                    moves, visits = search(position, self.random, meter, self.settings.baseline_rollouts,
                                           self.settings.max_moves, evaluator, root_noise=True)
                    if not meter.remaining:
                        raise BudgetExhausted
                    x, legal = self.actor.observe(position, moves)
                    target = torch.tensor(visits, dtype=torch.float32) / sum(visits)
                    choice = self.random.choices(range(len(moves)), weights=visits, k=1)[0]
                    episode.append(Example(x, legal, target, position.seat))
                    meter.apply(position, moves[choice])
                    self.train_moves += 1
                    enough = max(self.settings.batch_size, self.settings.baseline_warmup)
                    if len(self.replay) >= enough and self.train_moves % self.settings.baseline_update_every == 0:
                        self.update(meter)
            except BudgetExhausted:
                meter.counts["budget_stop_games"] += 1
                meter.counts["replay_transitions_discarded"] += len(episode)
                return
            status = result_for(position, self.settings.max_moves, 1)
            meter.counts[f"matches_{status}"] += 1
            for row in episode:
                value_seat1 = {"W": 1., "L": -1., "D": 0., "C": 0.}[status]
                row.value = value_seat1 if row.seat == 1 else -value_seat1
            meter.counts["replay_transitions_added"] += len(episode)
            meter.counts["replay_transitions_evicted"] += max(0, len(self.replay) + len(episode) - self.replay.maxlen)
            self.replay.extend(episode)
