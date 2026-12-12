"""Read-only rule authority and decision-level game interface."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import jpype

from hgnn_boardgame.java_runtime import ensure_jvm
from .protocol import checksum, game_specs


@dataclass(frozen=True)
class Decision:
    key: str
    move: object
    actions: tuple


class Position:
    def __init__(self, environment, context, steps=0, previous_seat=None):
        self.environment, self.context = environment, context
        self.steps, self.previous_seat = steps, previous_seat
        self._legal = None

    @property
    def seat(self):
        state = self.context.state()
        return int(state.playerToAgent(int(state.mover())))

    @property
    def terminal(self):
        return bool(self.context.trial().over())

    @property
    def winner(self):
        if not self.terminal:
            raise ValueError("The trial has no final ranking")
        rankings = list(self.context.trial().ranking())
        if rankings[1] == rankings[2]:
            return 0
        role = 1 if rankings[1] < rankings[2] else 2
        return int(self.context.state().playerToAgent(role))

    def raw_moves(self):
        if self._legal is None:
            self._legal = tuple(self.environment.game.moves(self.context).moves()) if not self.terminal else ()
        return self._legal

    def decisions(self):
        seen = {}
        for move in self.raw_moves():
            actions = tuple(move.getActionsWithConsequences(self.context))
            details = tuple(str(action.toTrialFormat(self.context)) for action in actions)
            key = repr((int(move.mover()), int(move.fromNonDecision()), int(move.toNonDecision()),
                        str(move.fromType()), str(move.toType()), int(move.levelMinNonDecision()),
                        int(move.levelMaxNonDecision()), details))
            ordinal = seen.get(key, 0)
            seen[key] = ordinal + 1
            yield Decision(f"{key}#{ordinal}", move, actions)

    def apply(self, move):
        self.previous_seat = self.seat
        self.environment.game.apply(self.context, move)
        self.steps += 1
        self._legal = None

    def copy(self):
        return Position(self.environment, self.environment.Context(self.context),
                        self.steps, self.previous_seat)


class Environment:
    def __init__(self, game, spec):
        self.game, self.spec = game, spec
        self.id = spec["id"]
        self.Context = jpype.JClass("other.context.Context")
        self.Trial = jpype.JClass("other.trial.Trial")
        self.board = game.board()
        self.site_type = self.board.defaultSite()
        self.topology = self.board.topology()
        sites = {"Cell": self.topology.cells, "Vertex": self.topology.vertices, "Edge": self.topology.edges}
        self.elements = list(sites[str(self.site_type)]())
        self.expanded = str(game.description().expanded())
        self.raw = str(game.description().raw())
        if self.board.numSites() != spec["board_sites_ludii"] or list(map(str, game.getOptions())) != spec["options"]:
            raise ValueError(f"Ludii selected unexpected board/options for {self.id}")
        wrapper = jpype.JClass("utils.LudiiGameWrapper")(game)
        if (wrapper.numPlayers() != 2 or wrapper.isStochasticGame() or
                wrapper.isImperfectInformationGame() or wrapper.isSimultaneousMoveGame()):
            raise ValueError(f"Expected a deterministic, perfect-information two-player game: {self.id}")

    def start(self):
        ctx = self.Context(self.game, self.Trial(self.game))
        self.game.start(ctx)
        return Position(self, ctx)


class Suite:
    def __init__(self, root, work, protocol, jvm=None):
        self.root = Path(root).resolve()
        self.jar = self.root / protocol["engine"]["jar"]
        self.specs = game_specs(protocol)
        if checksum(self.jar) != protocol["engine"]["sha256"]:
            raise ValueError("Unexpected Ludii JAR")
        ensure_jvm(self.jar, work, jvm)
        self.Loader = jpype.JClass("other.GameLoader")
        self.options = jpype.JClass("java.util.ArrayList")
        self.file = jpype.JClass("java.io.File")
        version = str(jpype.JClass("utils.LudiiGameWrapper").ludiiVersion())
        if version != protocol["engine"]["version"]:
            raise ValueError(f"This JVM loaded Ludii {version}, expected {protocol['engine']['version']}")

    @lru_cache(maxsize=None)
    def environment(self, game_id):
        spec = self.specs[game_id]
        options = self.options()
        for option in spec["options"]:
            options.add(option)
        if "lud_file" in spec:
            file = self.root / spec["lud_file"]
            if checksum(file) != spec["sha256_lud"]:
                raise ValueError(f"Rules hash mismatch for {game_id}")
            game = self.Loader.loadGameFromFile(self.file(str(file)), options)
        else:
            with ZipFile(self.jar) as jar:
                rules = jar.read(spec["lud"])
            if sha256(rules).hexdigest() != spec["sha256_lud"]:
                raise ValueError(f"Rules hash mismatch for {game_id}")
            game = self.Loader.loadGameFromName("/" + spec["lud"], options)
        if game is None:
            raise ValueError(f"Ludii could not compile {game_id}")
        return Environment(game, spec)
