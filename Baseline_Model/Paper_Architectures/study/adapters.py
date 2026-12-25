"""Common semantic fields over the four native games in the experiment sheet."""

from functools import cached_property
from pathlib import Path
import hashlib

import torch

from Experiments.adapters import Adapter, module

GAMES = ("Hex", "GameOfY", "Chess", "Xiangqi")
# Occupancy columns are absolute so both color-specific GraphDQN heads are usable.
ROLES = "PNBRQKAC"
COLUMNS = (
    "empty", "first_stone", "second_stone",
    *(f"{side}_{role}" for side in ("first", "second") for role in ROLES),
    "first_to_move", "row", "column", "own_boundary", "other_boundary",
    "boundary_a", "boundary_b", "boundary_c", "own_neighbors", "other_neighbors",
    "swap_available", "swap_rule", "last_move", "move_clock", "repetition", "history",
    "castle_first_short", "castle_first_long", "castle_second_short", "castle_second_long",
    "en_passant_target", "own_palace", "other_palace", "own_soldier_crossed",
    "in_check", "valid", "relative_board_size",
)
ACTION_COLUMNS = (
    "placement", "swap", "capture", "check", "castling", "en_passant",
    "promote_queen", "promote_rook", "promote_bishop", "promote_knight",
    "cannon", "horse", "elephant", "crosses_river", "repetition",
    "wins_now", "draws_now", "src_row", "src_col", "dst_row", "dst_col",
)
N = {name: i for i, name in enumerate(COLUMNS)}
A = {name: i for i, name in enumerate(ACTION_COLUMNS)}
SPECIAL_ACTIONS = ("swap",)


class StudyAdapter(Adapter):
    """Keep each native move string and expose one fixed-schema row per legal move."""

    def __init__(self, game, board_kwargs, cache_size):
        if game not in GAMES:
            raise ValueError(f"Unsupported study game {game!r}; choose {', '.join(GAMES)}")
        super().__init__(game, board_kwargs, cache_size)
        example = self.board()
        if game == "GameOfY" and example.variant != "triangle":
            raise ValueError("The study adapter uses triangle Game of Y only")
        self.side_length = 9 if game == "Xiangqi" else 8 if game == "Chess" else example.size
        self.rows = 10 if game == "Xiangqi" else self.side_length

    @cached_property
    def rule_hashes(self):
        folder = Path(module(self.game, "rules").__file__).parent
        names = ("rules", "environment", "encoding", "actions", "topology", "hypergraphs")
        return {name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name in names if (path := folder / (name + ".py")).is_file()}

    def observe_board(self, board):
        native = super().observe_board(board)
        legal = native["candidates"]
        active = legal["node_mask"].nonzero(as_tuple=True)[0]
        native_state = native["state"][active]
        node_lookup = {name: native_state[:, i] for i, name in enumerate(module(self.game, "encoding").FEATURE_NAMES)}
        if list(native["moves"]) != self.legal_names(board):
            # Native encoders may order legal actions differently from state engines.
            if sorted(native["moves"]) != sorted(self.legal_names(board)):
                raise ValueError("Native observation and referee disagree on legal actions")
        if len(set(native["moves"])) != len(native["moves"]):
            raise ValueError("Duplicate legal move names")

        row, col = coordinates(self.game, board, self.side_length)
        count = len(row)
        site_ids = row * self.side_length + col
        if len(site_ids.unique()) != count:
            raise ValueError("Native sites collide on the tensor grid")
        x = torch.zeros(count, len(COLUMNS))
        x[:, N["valid"]] = 1
        x[:, N["first_to_move"]] = bool(board.turn)
        x[:, N["row"]] = row / max(self.rows - 1, 1)
        x[:, N["column"]] = col / max(self.side_length - 1, 1)
        x[:, N["relative_board_size"]] = count / 169
        if self.game in ("Hex", "GameOfY"):
            for dest, src in {
                "first_stone":"p1", "second_stone":"p2", "own_neighbors":"friendly_neighbors",
                "other_neighbors":"enemy_neighbors", "last_move":"last_placement",
            }.items():
                x[:, N[dest]] = node_lookup[src][:count]
            if self.game == "Hex":
                own, other = ("p1", "p2") if board.turn else ("p2", "p1")
                for dest, src in (("own_boundary", own), ("other_boundary", other)):
                    x[:, N[dest]] = torch.maximum(node_lookup[src + "_start"], node_lookup[src + "_end"])[:count]
            else:
                for name in "abc":
                    x[:, N["boundary_" + name]] = node_lookup["edge_" + name][:count]
            x[:, N["swap_rule"]] = board.swap
            x[:, N["swap_available"]] = "swap" in native["moves"]
            x[:, N["history"]] = min(len(board.moves) / 200, 1)
        else:
            colors = ("W", "B") if self.game == "Chess" else ("red_", "black_")
            for side, prefix in zip(("first", "second"), colors, strict=True):
                for role in ROLES:
                    if (tensor := node_lookup.get(prefix + role)) is not None:
                        x[:, N[side + "_" + role]] = tensor[:count]
            extra = {
                "halfmove_clock":"move_clock", "no_capture_clock":"move_clock", "repetition_count":"repetition",
                "history_plies":"history", "history_length":"history", "castle_K":"castle_first_short",
                "castle_Q":"castle_first_long", "castle_k":"castle_second_short", "castle_q":"castle_second_long",
                "en_passant_target":"en_passant_target", "in_check":"in_check", "crossed_soldier":"own_soldier_crossed",
            }
            if self.game == "Xiangqi":
                own, other = ("red_palace", "black_palace") if board.turn else ("black_palace", "red_palace")
                extra.update({own:"own_palace", other:"other_palace"})
            for src, dest in extra.items():
                if (tensor := node_lookup.get(src)) is not None:
                    x[:, N[dest]] = tensor[:count]
        x[:, N["empty"]] = node_lookup["empty"][:count]

        if len(active) != count:
            raise ValueError("Native mask and playable semantic layout disagree")
        compact = torch.full((len(legal["node_mask"]),), -2, dtype=torch.long)
        compact[active] = torch.arange(count)

        def compact_endpoints(ids):
            mapped = torch.where(ids >= 0, compact[ids.clamp_min(0)], ids)
            if (mapped < -1).any():
                raise ValueError("A legal endpoint refers to a nonplayable site")
            return mapped

        source, target = compact_endpoints(legal["source"]), compact_endpoints(legal["target"])
        features = torch.zeros(len(source), len(ACTION_COLUMNS))
        aliases = {
            "gives_check":"check", "successor_repetitions":"repetition", "successor_repetition":"repetition",
            "soldier_crosses_river":"crosses_river",
        }
        for index, name in enumerate(module(self.game, "actions").ACTION_FEATURE_NAMES):
            name = aliases.get(name, name)
            if name in A:
                features[:, A[name]] = legal["features"][:, index]
        for ids, prefix in ((source, "src"), (target, "dst")):
            features[:, A[prefix + "_row"]] = torch.where(ids >= 0, x[ids.clamp_min(0), N["row"]], -1.)
            features[:, A[prefix + "_col"]] = torch.where(ids >= 0, x[ids.clamp_min(0), N["column"]], -1.)
        special = features[:, A["swap"]].bool()
        if any(name not in SPECIAL_ACTIONS for name, end in zip(native["moves"], target.tolist()) if end < 0):
            raise ValueError("Unmapped special action")
        if not torch.equal(target < 0, special):
            raise ValueError("Native swap must use a separate action token")

        incidence = native["H"][active].float()
        prior = torch.tensor(getattr(self, "forest_prior", None) or (1., 1., 1.), dtype=torch.float32)
        return dict(state=x, H=incidence, moves=native["moves"], candidates=dict(
            source=source, target=target, features=features, sites=site_ids,
            shape=torch.tensor([self.rows, self.side_length]), first=torch.tensor(bool(board.turn)), rf_prior=prior,
        ))


def coordinates(game, board, width):
    if game == "GameOfY":
        points = [(row, col) for row in range(board.size) for col in range(row + 1)]
        return tuple(torch.tensor(values) for values in zip(*points, strict=True))
    count = 90 if game == "Xiangqi" else 64 if game == "Chess" else board.size ** 2
    index = torch.arange(count)
    return index // width, index % width
