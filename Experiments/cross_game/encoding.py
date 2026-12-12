"""Versioned, size-independent state and legal move features."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from .relations import AFFECTED, SOURCE, TARGET, Geometry, Group, KINDS

SCHEMA = "ludii_semantic_actor_v1"
NUMERIC_NODE = ("x", "y", "z", "level", "stack_height", "adjacent_degree", "public_piece_state")
SITE_TYPES = ("Cell", "Vertex", "Edge")
OCCUPANTS = ("empty", "self", "opponent", "neutral")
NODE_FLAGS = ("stack_slot", "addable_piece", "steps", "hops", "slides", "promoted",
              "last_from", "last_to", "forced_from", "own_goal_region", "opponent_goal_region")
NUMERIC_GLOBAL = ("official_score_self", "official_score_opponent", "consecutive_passes",
                  "position_occurrences_if_tracked_by_rule", "decisions_elapsed")
GLOBAL_FLAGS = ("seat_one_to_move", "seats_swapped", "swap_legal", "same_agent_as_previous_decision",
                "continued_capture", "setup_phase", "placement_phase", "movement_phase")
VOCAB = ("add", "move", "remove", "flip", "promote", "swap", "pass", "set_state",
         "continue_turn", "other")
NODE_WIDTH = 2 * len(NUMERIC_NODE) + len(SITE_TYPES) + len(OCCUPANTS) + len(NODE_FLAGS)
GLOBAL_WIDTH = 2 * len(NUMERIC_GLOBAL) + len(GLOBAL_FLAGS)
EVENT_WIDTH = len(VOCAB) + 6
SCHEMA_HASH = sha256(json.dumps(
    [SCHEMA, NUMERIC_NODE, SITE_TYPES, OCCUPANTS, NODE_FLAGS, NUMERIC_GLOBAL, GLOBAL_FLAGS, VOCAB, KINDS]
).encode()).hexdigest()


def masked(values):
    return [entry for value in values for entry in (0.0 if value is None else value, value is not None)]


def bounded(value):
    return value / (1 + abs(value))


@dataclass(frozen=True)
class Event:
    kind: str
    source: int
    target: int
    features: tuple[float, ...]


@dataclass(frozen=True)
class Candidate:
    key: str
    source: int
    target: int
    related: tuple[int, ...]
    events: tuple[Event, ...]
    enemies_changed: int
    promoted: bool


@dataclass(frozen=True)
class Observation:
    nodes: torch.Tensor
    public: torch.Tensor
    static: tuple[Group, ...]
    dynamic: tuple[Group, ...]
    candidates: tuple[Candidate, ...]


class Encoder:
    def __init__(self, environment):
        self.env = environment
        self.geometry = Geometry(environment)
        self.site_type = environment.site_type
        self.site_features = [category == str(self.site_type) for category in SITE_TYPES]
        self.max_level = max(1, self.geometry.stack_limit - 1)
        self.max_degree = max(1, *self.geometry.degrees)
        self.token_counts = Counter()
        self.moves_by_type = {"Add": "add", "Move": "move", "Remove": "remove",
                              "Promote": "promote", "Swap": "swap", "Pass": "pass",
                              "SetState": "set_state", "SetScore": "set_state",
                              "SetNextPlayer": "continue_turn"}

    def piece(self, container, site, level):
        if self.geometry.stack_limit > 1:
            args = (site, level, self.site_type)
            if level >= container.sizeStack(site, self.site_type):
                return 0, 0, None
        else:
            args = (site, self.site_type)
        what = int(container.what(*args))
        if not what:
            return 0, 0, None
        state = int(container.state(*args))
        owner = state if what in self.geometry.faces and state in (1, 2) else int(container.who(*args))
        return what, owner, state

    def slot(self, site, level, site_type):
        if self.site_type != site_type:
            return -1
        return self.geometry.nodes.get((site, max(0, level)), -1)

    def candidate(self, decision, pieces, mover):
        move = decision.move
        source = self.slot(int(move.fromNonDecision()), int(move.levelFrom()), move.fromType())
        target = self.slot(int(move.toNonDecision()), int(move.levelTo()), move.toType())
        events = []
        enemies = 0
        for action in decision.actions:
            kind = self.moves_by_type.get(str(action.actionType()), "other")
            before = self.slot(int(action.from_()), int(action.levelFrom()), action.fromType())
            after = self.slot(int(action.to()), int(action.levelTo()), action.toType())
            piece_index, owner, state = pieces[after] if after >= 0 else (0, 0, None)
            if kind == "set_state" and piece_index in self.geometry.faces and int(action.state()) != state:
                kind = "flip"
            if kind == "add":
                before = -1
                what = int(action.what())
                owner = (int(action.state()) if what in self.geometry.faces else
                         int(self.geometry.components[what].owner()) if what > 0 else 0)
            elif kind == "move" and before >= 0:
                owner = pieces[before][1]
            elif kind in ("continue_turn", "set_state") and not owner:
                owner = int(action.who())
            if kind in ("remove", "flip") and owner == 3 - mover:
                enemies += 1
            if action.isDecision() and kind in ("add", "move", "promote"):
                source, target = before, after
            token_levels = (
                int(action.levelFrom()) / self.max_level if before >= 0 and self.geometry.stack_limit > 1 else None,
                int(action.levelTo()) / self.max_level if after >= 0 and self.geometry.stack_limit > 1 else None,
            )
            categories = tuple(k == kind for k in VOCAB)
            features = (*categories, *masked(token_levels), owner == mover, owner == 3 - mover)
            events.append(Event(kind, before, after, features))
        if move.isPass() or move.isSwap():
            source = target = -1
        if not events:
            raise ValueError(f"Ludii returned an empty action sequence for {decision.key}")
        related = tuple(sorted({index for event in events for index in (event.source, event.target)
                                if index >= 0} | {i for i in (source, target) if i >= 0}))
        return Candidate(decision.key, source, target, related, tuple(events), enemies,
                         any(event.kind == "promote" for event in events))

    def encode(self, position, decisions=None):
        if position.environment is not self.env or position.terminal:
            raise ValueError("Encode only nonterminal positions in this environment")
        decisions = tuple(position.decisions()) if decisions is None else tuple(decisions)
        if not decisions:
            raise ValueError("A nonterminal position must expose a legal decision")
        context = position.context
        state = context.state()
        mover = int(state.mover())
        container = context.containerState(0)
        slots = self.geometry.slots
        pieces = [self.piece(container, site, level) for site, level in slots]
        candidates = tuple(self.candidate(decision, pieces, mover) for decision in decisions)
        self.token_counts.update(event.kind for candidate in candidates for event in candidate.events)
        additions = {move.target for move in candidates if any(event.kind == "add" for event in move.events)}
        moving = any(event.kind == "move" for move in candidates for event in move.events)
        same_seat = position.seat == position.previous_seat
        continuation = same_seat and bool(self.env.game.hasSequenceCapture())
        froms = {move.source for move in candidates if move.source >= 0} if continuation else set()
        forced = next(iter(froms)) if len(froms) == 1 else -1
        last = context.trial().lastMove() if position.steps else None
        last_from = (int(last.fromNonDecision()) if last and not (last.isSwap() or last.isPass())
                     and str(last.actionType()) != "Add" else -1)
        last_to = int(last.toNonDecision()) if last and not (last.isSwap() or last.isPass()) else -1
        level_from = int(last.levelFrom()) if last else -1
        level_to = int(last.levelTo()) if last else -1
        if last is not None and self.geometry.stack_limit > 1 and last_to >= 0:
            level_to = int(container.sizeStack(last_to, self.site_type)) - 1
        common_regions = self.geometry.goal_sites[0]
        self_regions = self.geometry.goal_sites[mover] | common_regions
        opponent_regions = self.geometry.goal_sites[3 - mover] | common_regions

        nodes = []
        for index, ((site, level), (what, owner, local)) in enumerate(zip(slots, pieces, strict=True)):
            stack = self.geometry.stack_limit > 1
            values = (*self.geometry.coordinates[index], level / self.max_level if stack else None,
                      int(container.sizeStack(site, self.site_type)) / self.geometry.stack_limit if stack else None,
                      self.geometry.degrees[index] / self.max_degree, None if local is None else bounded(local))
            occupied = 0 if not what else 1 if owner == mover else 2 if owner == 3 - mover else 3
            promoted = bool(what and self.geometry.promotes and
                            str(self.geometry.components[what].getNameWithoutNumber()).startswith("Double"))
            flags = (
                stack, index in additions,
                *(owner in (1, 2) and motion for motion in self.geometry.motion),
                promoted, site == last_from and (not stack or level == level_from),
                site == last_to and (not stack or level == level_to),
                index == forced, site in self_regions, site in opponent_regions,
            )
            nodes.append((*masked(values), *self.site_features,
                          *(occupied == k for k in range(len(OCCUPANTS))), *flags))

        public = [
            *masked((bounded(context.score(mover)) if self.geometry.scores else None,
                     bounded(context.score(3 - mover)) if self.geometry.scores else None,
                     bounded(state.numConsecutivesPasses()), None, position.steps / 256)),
            position.seat == 1, state.playerToAgent(1) != 1, any(d.move.isSwap() for d in decisions),
            same_seat, continuation, False, bool(additions), moving,
        ]
        dynamic = set()
        for move in candidates:
            if len(move.related) > 1:
                members = tuple((index, (SOURCE if index == move.source else 0) |
                                 (TARGET if index == move.target else 0) |
                                 (AFFECTED if index not in (move.source, move.target) else 0))
                                for index in move.related)
                dynamic.add(Group("move", members))
        return Observation(torch.tensor(nodes, dtype=torch.float32),
                           torch.tensor(public, dtype=torch.float32), self.geometry.groups,
                           tuple(sorted(dynamic)), candidates), decisions
