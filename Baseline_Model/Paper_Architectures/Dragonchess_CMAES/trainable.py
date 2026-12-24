"""Dragonfish's 25-coefficient evaluator exposed to the shared SAC/ESP pipeline."""

from dataclasses import dataclass
import hashlib
from importlib import import_module
from math import log
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from Experiments.adapters import Adapter


UPSTREAM = Path(__file__).resolve().parent / "upstream"
PIECES = tuple(p for p in range(1, 16) if p != 10)
SCORE_SCALE = 600.0
REPRESENTATION = "dragonchess-author-python-4447779-v1"

# A native no-capture draw four plies away. Used only for reduced integration tests.
SMOKE_BOARD = dict(setup=[[109, 10], [177, -10]], no_capture_count=246)


def author_engine():
    """Load the historical modules with their original absolute imports."""
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    sys.path.insert(0, str(UPSTREAM))
    try:
        names = ("bitboard", "moves", "game", "bots.dragonfish_evo")
        modules = {name: import_module(name) for name in names}
        for name, module in modules.items():
            if not Path(module.__file__).resolve().is_relative_to(UPSTREAM):
                raise ImportError(f"{name} is already loaded from another package. Use a separate Python process.")
        return modules["game"].Game, modules["bots.dragonfish_evo"]
    finally:
        sys.path.remove(str(UPSTREAM))


class DragonBoard:
    def __init__(self, game_cls, evaluator, options):
        raw = self.native = game_cls()
        self.evaluator = evaluator
        self.history = []
        setup = options.get("setup")
        if setup is not None:
            if (len({site for site, _ in setup}) != len(setup)
                    or any(type(site) is not int or not 0 <= site < raw.board.size
                           or type(piece) is not int or not 1 <= abs(piece) <= 15 for site, piece in setup)
                    or sum(piece == 10 for _, piece in setup) != 1
                    or sum(piece == -10 for _, piece in setup) != 1):
                raise ValueError("Dragonchess setup needs distinct valid sites and one king per side")
            raw.board.fill(0)
            for site, piece in setup:
                raw.board[site] = piece
        raw.no_capture_count = options.get("no_capture_count", 0)
        if type(raw.no_capture_count) is not int or not 0 <= raw.no_capture_count < 250:
            raise ValueError("Initial no_capture_count must be in [0, 250)")
        raw.update()

    @property
    def turn(self):
        return self.native.current_turn == "Gold"


@dataclass(frozen=True)
class Outcome:
    winner: bool | None

    def result(self):
        return "1/2-1/2" if self.winner is None else "1-0" if self.winner else "0-1"


def encode_move(move):
    return ":".join(str(int(value)) for value in move)


def decode_move(name):
    return tuple(int(part) for part in name.split(":"))


def coefficients(evo, pos):
    """Prepare the original positional terms and the signed material basis."""
    points = pos["board"]
    flipped = evo.colorflip(pos)
    counts = [float((np.count_nonzero(points == p) - np.count_nonzero(points == -p))
                    * evo.stockfish_original[p]) for p in PIECES]
    difference = lambda f: f(pos) - f(flipped)
    terms = [difference(evo.psqt_mg), evo.imbalance_total(pos), difference(evo.pawns_mg),
             difference(evo.board_activity_penalty), difference(evo.mobility_mg), difference(evo.threats_mg),
             difference(evo.passed_mg), difference(evo.space), difference(evo.king_mg),
             difference(evo.dragon_center_bonus)]
    color = 1 if pos["turn"] == "Gold" else -1
    return [*counts, *terms, evo.phase(pos), evo.tempo(pos), 100 - evo.rule50(pos),
            evo.king_attack_bonus(pos, color)]


class DragonAdapter(Adapter):
    # This external engine has no project ReplayDetails cell definitions.
    replay_details = False

    def __init__(self, board_options=None, encoding_cache_size=128):
        self.game = "Dragonchess"
        self.board_kwargs = dict(board_options or {})
        if set(self.board_kwargs) - {"setup", "no_capture_count"}:
            raise ValueError("Unrecognized Dragonchess board option")
        from collections import OrderedDict
        self.cache = OrderedDict()
        self.cache_size = encoding_cache_size
        self.game_cls, self.evaluator = author_engine()
        digest = hashlib.sha256(Path(__file__).read_bytes())
        for name in ("game.py", "moves.py", "bitboard.py", "bots/dragonfish_evo.py"):
            digest.update((UPSTREAM / name).read_bytes())
        self.representation_info = (REPRESENTATION, digest.hexdigest())

    def board(self):
        return DragonBoard(self.game_cls, self.evaluator, self.board_kwargs)

    def snapshot(self, board):
        return dict(game=self.game, native=dict(root=self.board_kwargs, moves=list(board.history)))

    def restore(self, observation):
        data = observation["native"]
        if observation["game"] != self.game or data["root"] != self.board_kwargs:
            raise ValueError("Dragonchess snapshot belongs to another game or rule setup")
        board = self.board()
        for move in data["moves"]:
            self.push(board, move)
        return board

    def outcome(self, board):
        game = board.native
        if game.game_over:
            return Outcome({"Gold": True, "Scarlet": False, "Draw": None}[game.winner])
        return None

    def legal_names(self, board):
        if self.outcome(board) is not None:
            return []
        # The historical Game enumerator also includes ambiguous moves to owned
        # pieces. The author's Dragonfish move generator filters those.
        side = 1 if board.turn else -1
        legal = set(self.evaluator.get_all_moves((board.native.board, side), side))
        return [encode_move(move) for move in board.native.get_all_moves() if move in legal]

    def push(self, board, move):
        if move not in self.legal_names(board):
            raise ValueError(f"Illegal Dragonchess move: {move}")
        board.native.make_move(decode_move(move))
        board.native.update()
        board.history.append(move)

    def observe_board(self, board):
        game, evo = board.native, self.evaluator
        position = evo.position_from_game(game)
        moves = self.legal_names(board)
        side = 1 if board.turn else -1
        features = []
        for name in moves:
            move = decode_move(name)
            points, turn = evo.simulate_move((game.board, side), move)
            captured = move[2] in (evo.CAPTURE, evo.AFAR) and game.board[move[1]] != 0
            next_position = dict(board=points, turn="Gold" if turn == 1 else "Scarlet",
                                 no_capture_count=0 if captured else game.no_capture_count + 1)
            features.append(coefficients(evo, next_position))
        return dict(state=torch.tensor(coefficients(evo, position), dtype=torch.float64), H=torch.empty(0, 0),
                    moves=moves, candidates=dict(
                        paper_afterstates=torch.tensor(features, dtype=torch.float64).reshape(-1, 28),
                        paper_side=torch.tensor(side, dtype=torch.float64),
                    ))


class DragonfishActor(nn.Module):
    architecture = "dragonfish"
    game = "Dragonchess"

    def __init__(self):
        super().__init__()
        # Neutral material multipliers and unit positional coefficients.
        self.material = nn.Parameter(torch.full((14,), -log(2), dtype=torch.float64))
        self.positional = nn.Parameter(torch.ones(11, dtype=torch.float64))
        self.register_buffer("constants", torch.tensor(1.0, dtype=torch.float64))
        self.network_config = dict(model="Dragonfish", genes=25, encoding="paper-signed-material-v1",
                                   score_scale=SCORE_SCALE)

    @staticmethod
    def trunc(x):
        # Keep the historical integer forward values and backpropagate through them.
        return x + (x.trunc() - x).detach()

    def score(self, basis):
        b = basis.to(self.positional)
        material = b[..., :14] @ (0.5 + 1.5 * self.material.sigmoid())
        mg = self.positional[0] * material + b[..., 14:24] @ self.positional[1:]
        phase, tempo, countdown, threat = b[..., 24:].unbind(-1)
        score = self.trunc((mg * phase + self.trunc(mg) * (128 - phase)) / 128)
        score = 16 * self.trunc(score / 16) + tempo * self.constants
        return self.trunc(score * countdown / 100) + threat * self.constants

    def native_forward(self, x, _graph, candidates):
        side = candidates["paper_side"].to(self.positional)
        logits = side * self.score(candidates["paper_afterstates"]) / SCORE_SCALE
        value = (side * self.score(x) / SCORE_SCALE).tanh()
        return logits, value

    def reset_sac_critic(self):
        nn.init.zeros_(self.positional)
        nn.init.zeros_(self.constants)

    def esp_groups(self):
        return {"material": ["material"], "position": ["positional"]}
