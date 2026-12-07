"""Native Othello observations for HGNN and SAC."""
import torch

from .rules import Board, DIRECTIONS, REPRESENTATION_VERSION

FEATURE_NAMES = ("empty", "current_disc", "opposing_disc", "row", "column", "legal_target")
ACTION_FEATURE_NAMES = ("pass", "flip_fraction", "corner", "edge")


def restore(snapshot):
    if snapshot["representation"] != REPRESENTATION_VERSION:
        raise ValueError("Incompatible Othello snapshot")
    return Board(**snapshot["root"], moves=snapshot["moves"])


def observe(board):
    size = board.size
    count = size ** 2
    moves = board.legal_moves
    player = 1 if board.turn else -1
    legal_targets = {int(move) for move in moves if move != "pass"}
    state = torch.tensor([
        [piece == 0, piece == player, piece == -player,
         row / (size - 1), column / (size - 1), index in legal_targets]
        for index, piece in enumerate(board.points)
        for row, column in [divmod(index, size)]
    ], dtype=torch.float32)

    related = torch.zeros((len(moves), count))
    features = torch.zeros((len(moves), len(ACTION_FEATURE_NAMES)))
    targets = []
    for index, move in enumerate(moves):
        if move == "pass":
            targets.append(-1)
            related[index].fill_(1)
            features[index, 0] = 1
            continue
        target = int(move)
        flips = board.flips(target, player)
        targets.append(target)
        related[index, [target, *flips]] = 1
        row, column = divmod(target, size)
        outer_row = row in (0, size - 1)
        outer_column = column in (0, size - 1)
        features[index] = torch.tensor([0, len(flips) / count,
                                        outer_row and outer_column, outer_row or outer_column])
    # Local neighbors plus one state-dependent edge per legal placement.
    local = torch.empty((count, count))
    local.zero_()
    for index in range(count):
        row, column = divmod(index, size)
        local[index, index] = 1
        for dr, dc in DIRECTIONS:
            r, c = row + dr, column + dc
            if 0 <= r < size and 0 <= c < size:
                local[r * size + c, index] = 1
    graph = torch.cat((local, related[[move != "pass" for move in moves]].T), dim=1)
    destinations = torch.tensor(targets, dtype=torch.long)
    candidates = dict(source=torch.full_like(destinations, -1), target=destinations,
                      related=related, features=features)
    return dict(state=state, H=graph, moves=moves, candidates=candidates)
