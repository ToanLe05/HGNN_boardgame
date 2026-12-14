"""Adapters for public binaries, source engines and projects' fixed controls."""
from collections import deque
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
import random
import subprocess
import sys
from threading import Thread
import time

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parents[1]


def one_file(pattern):
    matches = list(HOME.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one file for {pattern!r}, found {len(matches)}")
    return matches[0].resolve()


class EngineProcess:
    def __init__(self, command, cwd, timeout=30):
        self.timeout = timeout
        self.lines = Queue()
        self.errors = deque(maxlen=8)
        self.process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                        errors="replace", bufsize=1,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.reader = Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        self.error_reader = Thread(target=self.read_stderr, daemon=True)
        self.error_reader.start()

    def read_stdout(self):
        for line in self.process.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def read_stderr(self):
        for line in self.process.stderr:
            self.errors.append(line.strip())

    def diagnostics(self):
        return ' | '.join(self.errors.copy())[-1200:]

    def send(self, command):
        self.last_command = command.split()[0]
        if self.process.poll() is not None:
            raise RuntimeError(f"Engine exited with code {self.process.returncode}")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read(self, deadline):
        try:
            line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
        except Empty:
            raise TimeoutError(f"Engine response timed out after {self.last_command!r}. {self.diagnostics()}") from None
        if line is None:
            self.error_reader.join(timeout=0.2)
            raise RuntimeError(f"Engine closed stdout after {self.last_command!r}, exit {self.process.poll()}. {self.diagnostics()}")
        return line

    def until(self, predicate):
        deadline = time.monotonic() + self.timeout
        lines = []
        while True:
            line = self.read(deadline)
            if predicate(line):
                return lines, line
            lines.append(line)

    def close(self):
        try:
            if self.process.poll() is None:
                self.send("quit")
                self.process.wait(timeout=1)
        except (subprocess.TimeoutExpired, OSError, RuntimeError):
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            self.reader.join(timeout=2)
            self.process.stdout.close()
            self.error_reader.join(timeout=2)
            self.process.stderr.close()


def rank_coordinates(move, offset):
    import re

    return re.sub(r"([a-i])(10|[0-9])", lambda match: match[1] + str(int(match[2]) + offset), move)


class Uci:
    def __init__(self, game, spec):
        self.game = game
        self.spec = spec
        self.engine = None
        self.mode = spec.get("mode", "uci")

    def start(self, seat):
        binary = one_file(self.spec["binary"])
        self.engine = EngineProcess([str(binary)], binary.parent, timeout=self.spec.get('startup_timeout', 30))
        engine = self.engine
        engine.send(self.mode)
        lines, _ = engine.until(lambda line: line == self.mode + "ok")
        if self.mode == "ucci":
            engine.send("setoption usebook false")
            engine.send("setoption newgame")
            engine.send("isready")
            engine.until(lambda line: line == "readyok")
            engine.timeout = 30
            return
        options = {line.split(" type ", 1)[0][len("option name "):].lower()
                   for line in lines if line.startswith("option name ")}
        defaults = {"Threads": 1, "Hash": 32, "USI_Hash": 32, "Ponder": "false",
                    "USI_Ponder": "false", "OwnBook": "false"}
        explicit = self.spec.get("options", {})
        for key, value in (defaults | explicit).items():
            if key.lower() not in options:
                if key in explicit:
                    raise ValueError(f"Engine lacks required option {key}")
                continue
            if isinstance(value, str):
                value = value.replace("{project}", str(PROJECT))
            engine.send(f"setoption name {key} value {value}")
        engine.send("isready")
        engine.until(lambda line: line == "readyok")
        engine.send("usinewgame" if self.mode == "usi" else "ucinewgame")
        engine.send("isready")
        engine.until(lambda line: line == "readyok")
        engine.timeout = 30

    def select(self, board, history, legal):
        if self.game == "Chess":
            position = f"fen {board.root().fen()}"
        elif self.game == "Shogi":
            position = f"sfen {board.root['sfen']}"
        else:
            position = f"fen {board.root_fen if self.game == 'Xiangqi' else board.root['fen']}"
        if self.mode == "ucci":
            position = "fen " + board.root_fen.translate(str.maketrans("heHE", "nbNB"))
        if self.spec.get("zero_based_rank"):
            history = [rank_coordinates(move, -1) for move in history]
        if history:
            position += " moves " + " ".join(history)
        self.engine.send(f"position {position}")
        self.engine.send("go " + self.spec["limit"])
        _, line = self.engine.until(lambda value: value.startswith("bestmove ") or value == "nobestmove")
        if line == "nobestmove":
            return "(none)"
        move = line.split()[1]
        if self.game == "Shogi" and move == "win":
            return "declare_win"
        if self.spec.get("zero_based_rank"):
            move = rank_coordinates(move, 1)
        return move

    def close(self):
        if self.engine:
            self.engine.close()


class Gtp:
    def __init__(self, game, spec, config, seed):
        self.spec = spec
        self.game = game
        self.size = config.get("board", {}).get("size", 19 if game == "Go" else 13)
        self.komi = config.get("board", {}).get("komi", 7.5)
        self.seed = seed
        self.engine = None
        self.cursor = 0

    def query(self, command):
        self.engine.send(command)
        _, first = self.engine.until(lambda line: line.startswith(("=", "?")))
        parts, _ = self.engine.until(lambda line: not line)
        if first[0] == "?":
            raise ValueError(f"GTP rejected {command}: {first[1:].strip()}")
        return " ".join([first[1:].strip(), *parts]).strip()

    def start(self, seat):
        binary = one_file(self.spec["binary"])
        args = [arg.replace("{home}", HOME.as_posix()).replace("{seed}", str(self.seed))
                for arg in self.spec.get("args", [])]
        self.engine = EngineProcess([str(binary), *args], binary.parent, timeout=60)
        self.query(f"boardsize {self.size}")
        self.query("clear_board")
        if self.game == "Go":
            self.query(f"komi {self.komi}")
        for command in self.spec.get("setup", []):
            self.query(command)

    def select(self, board, history, legal):
        for index in range(self.cursor, len(history)):
            color = "B" if index % 2 == 0 else "W"
            self.query(f"play {color} {history[index]}")
        color = "B" if board.turn else "W"
        move = self.query(f"genmove {color}").split()[0]
        self.cursor = len(history) + 1
        if move.lower() in ("resign", "pass", "swap"):
            return move.lower()
        return move.upper() if self.game == "Go" else move.lower()

    def close(self):
        if self.engine:
            self.engine.close()


class Stateless:
    def start(self, seat):
        pass

    def close(self):
        pass


class RandomControl(Stateless):
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def select(self, board, history, legal):
        return self.rng.choice(sorted(legal))


class Teacher(Stateless):
    def __init__(self, game, spec):
        self.teacher = import_module(f"{game}.engine").SearchTeacher(spec["depth"], spec["nodes"])

    def select(self, board, history, legal):
        return self.teacher.label(board)["target"]


@lru_cache
def othello_net():
    import torch
    torch.set_num_threads(1)
    local = PROJECT / "Baseline_Model/AlphaZeroGeneralCheckpoint"
    sys.path.insert(0, str(local / "upstream"))
    try:
        from othello.OthelloGame import OthelloGame
        from othello.pytorch import NNet
    finally:
        sys.path.pop(0)
    NNet.args.cuda = False
    game = OthelloGame(6)
    network = NNet.NNetWrapper(game)
    network.load_checkpoint(str(local / "checkpoints"), "6x100x25_best.pth.tar")
    return game, network


class AlphaZeroOthello(Stateless):
    def select(self, board, history, legal):
        import numpy as np

        game, network = othello_net()
        actor = 1 if board.turn else -1
        points = np.array(board.points, dtype=np.int8).reshape(6, 6)
        index = dict(enumerate(str(i) for i in range(36))) | {36: "pass"}
        native_valid = game.getValidMoves(points, actor)
        if {index[i] for i in np.flatnonzero(native_valid)} != set(legal):
            raise ValueError("AlphaZero General and project Othello legal sets differ")
        probabilities, _ = network.predict(game.getCanonicalForm(points, actor))
        return index[int(np.where(native_valid, probabilities, -np.inf).argmax())]


class ScoreFourAI(Stateless):
    def __init__(self, spec):
        self.spec = spec
        folder = one_file("ScoreFour/ScoreFourAI/upstream/ScoreFourAI-*/src")
        sys.path.insert(0, str(folder))
        try:
            self.board_module = import_module("score_four.board")
            self.search_module = import_module("score_four.search")
        finally:
            sys.path.pop(0)

    def select(self, board, history, legal):
        from ScoreFour.rules import move_column, move_name

        native = self.board_module.Board()
        for move in history:
            native.play(move_column(move))
        if {move_name(c) for c in native.legal_moves()} != set(legal):
            raise ValueError("ScoreFourAI and project legal sets differ")
        return move_name(self.search_module.best_move(native, max_depth=self.spec["depth"]))


def build_opponent(game, spec, config, seed):
    adapter = spec["adapter"]
    if adapter == "uci":
        return Uci(game, spec)
    if adapter == "gtp":
        return Gtp(game, spec, config, seed)
    if adapter == "ludii":
        from ludii_adapter import Ludii

        return Ludii(game, spec, config)
    if adapter == "qubist":
        from qubist_adapter import Qubist

        return Qubist(spec)
    if adapter == "teacher":
        return Teacher(game, spec)
    if adapter == "random":
        return RandomControl(seed)
    if adapter == "az_othello":
        return AlphaZeroOthello()
    if adapter == "checkerboard":
        from checkerboard_adapter import CheckerBoardDll

        return CheckerBoardDll(spec)
    if adapter == "scorefourai":
        return ScoreFourAI(spec)
    raise ValueError(f"Unknown opponent adapter {adapter!r}")
