"""Mã hóa 4.288 hành động, bao gồm bốn lựa chọn phong cấp."""

import chess

ACTION_SIZE = 4288
PROMOTION_START = 4096

PROMOTION_PIECES = (
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT
)

def move_to_action(move: chess.Move) -> int:
    """Mã hóa nước cờ thành action index."""

    if move.promotion is None:
        return move.from_square * 64 + move.to_square

    if move.promotion not in PROMOTION_PIECES:
        raise ValueError("Unsupported promotion piece")

    fr = move.from_square
    to = move.to_square

    from_rank = chess.square_rank(fr)
    to_rank = chess.square_rank(to)
    from_file = chess.square_file(fr)
    to_file = chess.square_file(to)

    if from_rank == 6 and to_rank == 7:
        color_idx = 0  # White
    elif from_rank == 1 and to_rank == 0:
        color_idx = 1  # Black
    else:
        raise ValueError("Invalid promotion ranks")

    delta = to_file - from_file

    if delta not in (-1, 0, 1):
        raise ValueError("Invalid promotion direction")

    piece_idx = PROMOTION_PIECES.index(move.promotion)

    geometry_idx = (
        (color_idx * 8 + from_file) * 3
        + (delta + 1)
    )

    return (
        PROMOTION_START
        + geometry_idx * 4
        + piece_idx
    )


def action_to_move(action_idx: int) -> chess.Move:
    """Giải mã action index thành chess.Move."""

    if not 0 <= action_idx < ACTION_SIZE:
        raise ValueError("Action index out of range")

    if action_idx < PROMOTION_START:
        fr, to = divmod(action_idx, 64)
        return chess.Move(fr, to)

    offset = action_idx - PROMOTION_START

    geometry_idx, piece_idx = divmod(offset, 4)

    side_file, direction_idx = divmod(geometry_idx, 3)
    color_idx, from_file = divmod(side_file, 8)

    delta = direction_idx - 1
    to_file = from_file + delta

    if not 0 <= to_file < 8:
        raise ValueError("Unused promotion action")

    from_rank = 6 if color_idx == 0 else 1
    to_rank = 7 if color_idx == 0 else 0

    fr = chess.square(from_file, from_rank)
    to = chess.square(to_file, to_rank)

    return chess.Move(
        fr,
        to,
        promotion=PROMOTION_PIECES[piece_idx]
    )


PROMOTION_NAMES = {
    chess.QUEEN: "Queen",
    chess.ROOK: "Rook",
    chess.BISHOP: "Bishop",
    chess.KNIGHT: "Knight"
}


from . import rules

CLAIM_DRAW = "claim_draw"
CLAIM_DRAW_ACTION = ACTION_SIZE
ACTION_FEATURE_DIM = 13


def move_footprint(board, move):
    """Endpoints, traversed squares, EP victim and castling rook squares (standard chess)."""
    nodes = {move.from_square, move.to_square}
    nodes.update(chess.SquareSet(chess.between(move.from_square, move.to_square)))
    if board.is_en_passant(move):
        nodes.add(move.to_square - 8 if board.turn else move.to_square + 8)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = board.is_kingside_castling(move)
        nodes.update((chess.square(7 if kingside else 0, rank),
                      chess.square(5 if kingside else 3, rank)))
    return sorted(nodes)


def encode_candidates(board, moves):
    """One row per supplied legal move; row order is the policy contract."""
    import torch
    from .encoding import repetition_counts, position_key
    moves = list(moves)
    counts = repetition_counts(board)
    features = torch.zeros((len(moves), ACTION_FEATURE_DIM))
    related = torch.zeros((len(moves), 64))
    for i, move in enumerate(moves):
        if move == CLAIM_DRAW:
            if not rules.DRAW_CLAIMS_ENABLED:
                raise ValueError("Draw claims are globally disabled")
            if board.is_game_over() or not board.can_claim_draw():
                raise ValueError("No legal draw claim")
            related[i, :] = 1
            features[i, 12] = 1
            continue
        if move not in board.legal_moves:
            raise ValueError(f"Illegal candidate: {move}")
        related[i, move_footprint(board, move)] = 1
        if move.promotion:
            features[i, PROMOTION_PIECES.index(move.promotion)] = 1
        features[i, 4:8] = torch.tensor([board.is_capture(move), board.is_en_passant(move),
                                       board.is_castling(move), board.gives_check(move)])
        successor = board.copy(stack=False)
        successor.push(move)
        repetitions = counts[position_key(successor)] + 1
        features[i, 8:12] = torch.tensor([min(repetitions, 5) / 5,
                                       repetitions >= 3, repetitions >= 5,
                                       min(successor.halfmove_clock, 150) / 150])
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **{"source": torch.tensor([-1 if m == CLAIM_DRAW else m.from_square for m in moves], dtype=torch.long),
            "target": torch.tensor([-1 if m == CLAIM_DRAW else m.to_square for m in moves], dtype=torch.long),
            "related": related, "features": features})


def legal_candidates(board):
    if board.is_game_over(claim_draw=False):
        return []
    moves = list(board.legal_moves)
    if rules.DRAW_CLAIMS_ENABLED and board.can_claim_draw():
        moves.append(CLAIM_DRAW)
    return moves

ACTION_FEATURE_NAMES=('promote_queen','promote_rook','promote_bishop','promote_knight','capture','en_passant','castling','gives_check','successor_repetitions','threefold','fivefold','halfmove_clock','claim_draw')
