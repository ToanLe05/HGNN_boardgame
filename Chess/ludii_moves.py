"""Ánh xạ nước đi, phong cấp và chẩn đoán Ludii/python-chess."""
import re
import chess
from .actions import PROMOTION_PIECES

def ludii_to_uci(move_string, current_board):
    """Chuyển from/to của Ludii sang UCI; mặc định phong Hậu."""
    match = re.search(r'\bfrom=(\d+).*?\bto=(\d+)', move_string)
    if match is None:
        return None
    fr, to = map(int, match.groups())
    if not (0 <= fr < 64 and 0 <= to < 64):
        return None
    piece = current_board.piece_at(fr)
    promotion = chess.QUEEN if (
        piece is not None and piece.piece_type == chess.PAWN
        and chess.square_rank(to) in (0, 7)
    ) else None
    return chess.Move(fr, to, promotion=promotion).uci()


def get_valid_ludii_moves(game, context, board):
    ludii_moves = game.moves(context).moves()

    valid_moves = []
    seen = set()

    for i in range(ludii_moves.size()):
        ludii_move = ludii_moves.get(i)
        move_str = str(ludii_move)

        match = re.search(
            r'\bfrom=(\d+).*?\bto=(\d+)',
            move_str
        )

        if match is None:
            continue

        fr, to = map(int, match.groups())

        if not (0 <= fr < 64 and 0 <= to < 64):
            continue

        piece = board.piece_at(fr)

        if piece is None:
            continue

        is_promotion = (
            piece.piece_type == chess.PAWN
            and chess.square_rank(to) in (0, 7)
        )

        if is_promotion:
            promotion_options = PROMOTION_PIECES
        else:
            promotion_options = (None,)

        for promotion in promotion_options:
            chess_move = chess.Move(
                fr, to, promotion=promotion
            )

            if chess_move not in board.legal_moves:
                continue

            uci = chess_move.uci()

            if uci in seen:
                continue

            seen.add(uci)

            valid_moves.append({
                "ludii_move": ludii_move,
                "chess_move": chess_move,
                "uci": uci,
                "is_promotion": is_promotion
            })

    return valid_moves


def inspect_promotion_moves(game, board, context):
    legal_moves = game.moves(context).moves()

    print("FEN:", board.fen())
    print("\nCác nước đi Ludii có khả năng phong cấp:")

    for i in range(legal_moves.size()):
        move = legal_moves.get(i)
        move_str = str(move)

        match = re.search(
            r'from=(\d+).*?to=(\d+)',
            move_str
        )

        if match is None:
            continue

        fr, to = map(int, match.groups())

        if not (0 <= fr < 64 and 0 <= to < 64):
            continue

        piece = board.piece_at(fr)

        if piece is None or piece.piece_type != chess.PAWN:
            continue

        target_rank = chess.square_rank(to)

        if target_rank not in (0, 7):
            continue

        print("\nIndex:", i)
        print("Move:", move_str)
        print("From:", chess.square_name(fr))
        print("To:", chess.square_name(to))

        # Kiểm tra các action thành phần
        try:
            actions = move.actions()
            for j in range(actions.size()):
                print("Action:", str(actions.get(j)))
        except Exception as e:
            print("Không đọc được actions:", e)


def inspect_ludii_promotion(game, context, board, context_factory):
    """
    Kiểm tra cách Ludii xử lý phong cấp.
    Không thay đổi context gốc.
    """
    print("\n=== PROMOTION DIAGNOSTIC ===")
    print("FEN:", board.fen())

    legal_moves = game.moves(context).moves()

    for i in range(legal_moves.size()):
        move = legal_moves.get(i)

        match = re.search(
            r'from=(\d+).*?to=(\d+)',
            str(move)
        )

        if match is None:
            continue

        fr, to = map(int, match.groups())

        if not (0 <= fr < 64 and 0 <= to < 64):
            continue

        piece = board.piece_at(fr)

        if piece is None:
            continue

        if piece.piece_type != chess.PAWN:
            continue

        if chess.square_rank(to) not in (0, 7):
            continue

        print("\nOriginal move:", str(move))

        # Kiểm tra cấu trúc then()
        try:
            print("Then:", move.then())
        except Exception as e:
            print("Cannot inspect then():", e)

        # Tạo Context độc lập
        try:
            test_context = context_factory(context)
        except Exception as e:
            print("Cannot clone Context:", e)
            continue

        before_mover = test_context.state().mover()

        # Áp dụng nước phong cấp trên bản sao
        game.apply(test_context, move)

        after_mover = test_context.state().mover()

        print("Mover before:", before_mover)
        print("Mover after :", after_mover)
        print("Trial over  :", test_context.trial().over())

        # Kiểm tra các nước hợp lệ tiếp theo
        next_moves = game.moves(test_context).moves()

        print("Next legal moves:", next_moves.size())

        for j in range(min(12, next_moves.size())):
            print(" ", str(next_moves.get(j)))

        print("-" * 50)


def find_ludii_promotion_move(game, context, piece_name="Queen"):
    """
    Tìm hành động Promote tương ứng với loại quân mong muốn.
    Dùng tên component của Ludii thay vì hardcode what ID.
    """
    components = game.equipment().components()
    legal_moves = game.moves(context).moves()

    candidates = []

    for i in range(legal_moves.size()):
        move = legal_moves.get(i)
        move_str = str(move)

        match = re.search(r'\bwhat=(\d+)', move_str)

        if not move_str.startswith("[Promote:") or match is None:
            continue

        what_id = int(match.group(1))

        if not (0 <= what_id < len(components)):
            continue

        component = components[what_id]

        if component is None:
            continue

        component_name = str(component.name())

        if component_name.lower().startswith(piece_name.lower()):
            candidates.append(move)

    if len(candidates) != 1:
        available = [
            str(legal_moves.get(i))
            for i in range(legal_moves.size())
        ]

        raise RuntimeError(
            f"Expected exactly one promotion to {piece_name}, "
            f"found {len(candidates)}. "
            f"Available actions: {available}"
        )

    return candidates[0]
