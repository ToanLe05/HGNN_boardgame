"""Move translation for the original Ludii agents and project rule oracles."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path

from hgnn_boardgame.java_runtime import ensure_jvm

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parents[1]
JAR = HOME / "_shared/Ludii-1.3.14/upstream/Ludii-1.3.14.jar"


class GenericOracle:
    def __init__(self, path, options=()):
        from jpype import JClass

        self.Context = JClass("other.context.Context")
        self.Trial = JClass("other.trial.Trial")
        loader = JClass("other.GameLoader")
        selected = JClass("java.util.ArrayList")()
        for option in options:
            selected.add(option)
        if isinstance(path, Path):
            self.game = loader.loadGameFromFile(JClass("java.io.File")(str(path)), selected)
        else:
            self.game = loader.loadGameFromName(path, selected)
        if self.game is None:
            raise RuntimeError(f"Ludii did not load {path}")

    def start(self):
        ctx = self.Context(self.game, self.Trial(self.game))
        self.game.start(ctx)
        return ctx


class HavannahOracle(GenericOracle):
    def __init__(self, size):
        super().__init__("/lud/board/space/connection/Havannah.lud",
                         [f"Board Size/{size}x{size}", "Swap Rules/On"])
        from Havannah.rules import Board

        board = Board(size=size)
        self.names = board.names
        cells = self.game.board().topology().cells()
        xy = [(round(float(cell.centroid().y), 5), float(cell.centroid().x), i)
              for i, cell in enumerate(cells)]
        self.sites = {index: site for site, (_, _, index) in enumerate(sorted(xy))}
        for index, site in self.sites.items():
            neighbors = {self.sites[int(c.index())] for c in cells.get(index).adjacent()}
            if neighbors != set(board.neighbors[site]):
                raise ValueError("Havannah coordinate map is not adjacency preserving")

    def moves(self, ctx):
        return {"swap" if m.isSwap() else self.names[self.sites[int(m.to())]]: m
                for m in self.game.moves(ctx).moves()}

    def assert_position(self, board, ctx):
        site_type = self.game.board().defaultSite()
        container = ctx.containerState(0)
        points = [0] * len(board.points)
        for index, site in self.sites.items():
            player = int(container.who(index, site_type))
            if player:
                points[site] = int(ctx.state().playerToAgent(player))
        if tuple(points) != board.points:
            raise ValueError("Havannah stone map diverged")


class WatermelonOracle(GenericOracle):
    def __init__(self):
        super().__init__(PROJECT / "WatermelonChess/WatermelonChess.lud")

    def moves(self, ctx):
        from WatermelonChess.rules import move_name

        results = {}
        for move in self.game.moves(ctx).moves():
            if move.isPass():
                continue
            removals = [int(action.to()) for action in move.getActionsWithConsequences(ctx)
                        if str(action.getClass().getSimpleName()).startswith("ActionRemove")]
            if len(removals) > 1:
                raise ValueError("Expected at most one removed marker")
            name = move_name(int(move.from_()), int(move.to()), next(iter(removals), -1))
            results[name] = move
        return results

    def assert_position(self, board, ctx):
        container = ctx.containerState(0)
        site_type = self.game.board().defaultSite()
        points = tuple(int(container.who(i, site_type)) for i in range(21))
        if points != board.points:
            raise ValueError("Watermelon stone map diverged")


class ReversiOracle(GenericOracle):
    def __init__(self, size):
        super().__init__("/lud/board/space/territory/Reversi.lud",
                         [f"Board Size/{size}x{size}", "Start Rules/Fixed Start"])
        from Othello.rules import Board

        self.size = size
        ctx = self.start()
        rows = self.points(ctx)
        native = Board(size=size).points
        self.reflect = rows != native
        self.sites = {i: (i // size * size + (size - 1 - i % size) if self.reflect else i)
                      for i in range(size * size)}
        self.assert_position(Board(size=size), ctx)

    def points(self, ctx):
        site = self.game.board().defaultSite()
        container = ctx.containerState(0)
        return tuple({0: 0, 1: 1, 2: -1}[int(container.state(i, site))]
                     for i in range(self.size * self.size))

    def moves(self, ctx):
        return {"pass" if m.isPass() else str(self.sites[int(m.to())]): m
                for m in self.game.moves(ctx).moves()}

    def assert_position(self, board, ctx):
        if any(board.points[self.sites[i]] != point for i, point in enumerate(self.points(ctx))):
            raise ValueError("Othello placement or flips diverged")


class QubicStandardOracle(GenericOracle):
    def __init__(self):
        super().__init__(HOME / "Qubic/LudiiAdapter/standard76.lud")

    def moves(self, ctx):
        from Qubic.rules import move_name

        return {move_name(int(move.to())): move for move in self.game.moves(ctx).moves()}

    def assert_position(self, board, ctx):
        container = ctx.containerState(0)
        site_type = self.game.board().defaultSite()
        if tuple(int(container.who(i, site_type)) for i in range(64)) != board.points:
            raise ValueError("Qubic standard76 stone map diverged")


@lru_cache
def oracle_for(game, size, variant):
    ensure_jvm(JAR, HOME / "_work/java")
    if game == "Havannah":
        return HavannahOracle(size or 8)
    if game == "WatermelonChess":
        return WatermelonOracle()
    if game == "Othello":
        return ReversiOracle(size or 6)
    if game == "Qubic" and variant != "ludii56":
        return QubicStandardOracle()
    cls = import_module(f"{game}.ludii_oracle").LudiiOracle
    options = {"jar": JAR, "work": HOME / "_work/java"}
    if size is not None and game in {"Hex", "GameOfY"}:
        options["size"] = size
    return cls(**options)


class Ludii:
    def __init__(self, game, spec, config):
        board = config.get("board", {})
        self.oracle = oracle_for(game, board.get("size"), board.get("variant"))
        self.game_name = game
        self.game = self.oracle.game
        self.spec = spec
        self.ai = None
        self.cursor = 0

    def start(self, seat):
        from jpype import JClass

        self.seat = seat
        self.ctx = (self.oracle.start() if hasattr(self.oracle, "start")
                    else self.oracle.Context(self.game, self.oracle.Trial(self.game)))
        if not hasattr(self.oracle, "start"):
            self.game.start(self.ctx)
        agent = self.spec["agent"]
        if agent == "Metadata Softmax":
            self.ai = JClass("policies.softmax.SoftmaxFromMetadataSelection")()
        else:
            self.ai = JClass("utils.AIFactory").createAI(agent)
        if self.ai is None or not self.ai.supportsGame(self.game):
            raise ValueError(f"{agent} does not support {self.game.name()}")
        self.ai.initAI(self.game, seat)

    def choices(self):
        if self.game_name == "Agon":
            from Agon.rules import move_name

            return {move_name(int(m.from_()), int(m.to())): m
                    for m in self.game.moves(self.ctx).moves()}
        if self.game_name == "Checker":
            return self.oracle.complete_turns(self.ctx)
        if self.game_name == "MiniHexchess":
            return self.oracle.turns(self.ctx)
        return self.oracle.moves(self.ctx)

    def apply(self, mapped):
        if self.game_name in {"Checker", "MiniHexchess"}:
            self.ctx = mapped
        else:
            self.game.apply(self.ctx, mapped)

    def choose(self, ctx):
        budget = self.spec["budget"]
        return self.ai.selectAction(self.game, self.oracle.Context(ctx), budget["seconds"],
                                    budget["iterations"], budget["depth"])

    def choose_full_turn(self, choices):
        context = self.oracle.Context(self.ctx)
        start = int(context.trial().numMoves())
        player = int(context.state().mover())
        for _ in range(14):
            chosen = self.choose(context)
            self.game.apply(context, chosen)
            if context.trial().over() or int(context.state().mover()) != player:
                break
        else:
            raise ValueError("Unbounded capture or promotion in Ludii")
        trial = context.trial()
        for move, child in choices.items():
            expected = child.trial()
            if (trial.numMoves() == expected.numMoves()
                    and all(trial.getMove(i).equals(expected.getMove(i))
                            for i in range(start, int(trial.numMoves())))):
                return move
        raise ValueError("Ludii full turn did not match any translated project decision")

    def select(self, board, history, legal):
        for move in history[self.cursor:]:
            self.apply(self.choices()[move])
        self.cursor = len(history)
        if self.ctx.trial().over():
            raise ValueError("Ludii ended a position the project still considers live")
        mover = int(self.ctx.state().mover())
        if int(self.ctx.state().playerToAgent(mover)) != self.seat:
            raise ValueError("Ludii turn diverged from the project seat")
        choices = self.choices()
        if set(choices) != set(legal):
            raise ValueError(f"Legal set divergence: Ludii-only {set(choices) - set(legal)}, "
                             f"project-only {set(legal) - set(choices)}")
        if hasattr(self.oracle, "assert_position"):
            self.oracle.assert_position(board, self.ctx)
        if self.game_name in {"Checker", "MiniHexchess"}:
            return self.choose_full_turn(choices)
        chosen = self.choose(self.ctx)
        for name, candidate in choices.items():
            if candidate.equals(chosen):
                return name
        raise ValueError(f"Ludii returned an unmapped move: {chosen}")

    def close(self):
        if self.ai is not None:
            self.ai.closeAI()
