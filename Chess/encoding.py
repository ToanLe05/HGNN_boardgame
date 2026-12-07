"""Mã hóa trạng thái cờ vua thành 64 nút, mỗi nút 28 đặc trưng."""
import chess
import torch


STATE_FEATURE_DIM = 28

PIECE_TO_INDEX = {
    'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
    'p': 7, 'n': 8, 'b': 9, 'r': 10, 'q': 11, 'k': 12
}

FEATURE_NAMES = (
    ["empty", "WP", "WN", "WB", "WR", "WQ", "WK",
     "BP", "BN", "BB", "BR", "BQ", "BK"]
    + ["white_to_move"]
    + ["castle_K", "castle_Q", "castle_k", "castle_q"]
    + ["en_passant_target"]
    + ["file_position", "rank_position"]
    + ["halfmove_clock"]
    + ["repetition_count", "claim_threefold", "claim_fifty",
       "fivefold", "seventyfive", "history_plies"]
)

assert len(FEATURE_NAMES) == STATE_FEATURE_DIM

def board_to_tensor(board: chess.Board):
    """
    Encode trạng thái cờ vua thành Tensor (64, 28).

    Mỗi hàng tương ứng với một ô:
        0 = a1
        1 = b1
        ...
        63 = h8

    Features:
        0-12 : Piece occupancy
        13   : Side to move (1=White, 0=Black)
        14-17: Castling rights (K, Q, k, q)
        18   : En passant target square
        19   : File coordinate
        20   : Rank coordinate
        21   : Halfmove clock / 150
        22-27: Repetition and draw history summary
    """

    state = torch.zeros(
        (64, STATE_FEATURE_DIM),
        dtype=torch.float32
    )

    # -----------------------------------
    # 1. Thông tin toàn bàn cờ
    # -----------------------------------

    # Lượt chơi
    state[:, 13] = float(board.turn == chess.WHITE)

    # Quyền nhập thành
    state[:, 14] = float(
        board.has_kingside_castling_rights(chess.WHITE)
    )
    state[:, 15] = float(
        board.has_queenside_castling_rights(chess.WHITE)
    )
    state[:, 16] = float(
        board.has_kingside_castling_rights(chess.BLACK)
    )
    state[:, 17] = float(
        board.has_queenside_castling_rights(chess.BLACK)
    )

    # -----------------------------------
    # 2. Đặc trưng riêng của mỗi ô
    # -----------------------------------

    for square in chess.SQUARES:

        piece = board.piece_at(square)

        # Occupancy
        if piece is None:
            state[square, 0] = 1.0
        else:
            index = PIECE_TO_INDEX[piece.symbol()]
            state[square, index] = 1.0

        # File: a=0, h=1
        file_idx = chess.square_file(square)
        state[square, 19] = file_idx / 7.0

        # Rank: 1=0, 8=1
        rank_idx = chess.square_rank(square)
        state[square, 20] = rank_idx / 7.0

    # En passant: đánh dấu đúng ô mục tiêu
    # Có thể tồn tại ep_square dù không có
    # nước en passant hợp lệ; đây là target
    # theo trạng thái python-chess.
    if board.ep_square is not None:
        state[board.ep_square, 18] = 1.0

    # Includes prospective claims (a legal next move may enable a claim).
    state[:, 21] = min(board.halfmove_clock, 150) / 150.0
    state[:, 22] = repetition_count(board) / 5.0
    state[:, 23] = float(board.can_claim_threefold_repetition())
    state[:, 24] = float(board.can_claim_fifty_moves())
    state[:, 25] = float(board.is_fivefold_repetition())
    state[:, 26] = float(board.is_seventyfive_moves())
    state[:, 27] = len(board.move_stack) / 1000.0
    return state


def position_key(board):
    """Repetition identity excludes clocks; only legally usable EP matters."""
    return " ".join(board.fen(en_passant="legal").split()[:4])


def repetition_counts(board):
    from collections import Counter
    cursor = board.copy(stack=True)
    counts = Counter([position_key(cursor)])
    while cursor.move_stack:
        cursor.pop()
        counts[position_key(cursor)] += 1
    return counts


def repetition_count(board):
    return min(repetition_counts(board)[position_key(board)], 5)
