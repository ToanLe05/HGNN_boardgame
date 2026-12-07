"""Tạo ma trận liên thuộc cho các cấu trúc bàn cờ."""
import torch

def auto_generate_H_from_tensor(rows, cols):
    num_nodes = rows * cols
    hyperedges = []
    
    # 1. Tự động gom các nút theo Hàng (Rows)
    for r in range(rows):
        hyperedges.append([r * cols + c for c in range(cols)])
        
    # 2. Tự động gom các nút theo Cột (Columns)
    for c in range(cols):
        hyperedges.append([r * cols + c for r in range(rows)])
        
    # 3. Tự động gom các lân cận cục bộ (Ví dụ: Kernel 3x3)
    # Rất hữu ích để Agent học các chiến thuật cục bộ (như cờ vây)
    for r in range(rows - 2):
        for c in range(cols - 2):
            window = []
            for i in range(3):
                for j in range(3):
                    window.append((r + i) * cols + (c + j))
            hyperedges.append(window)

    # Chuyển đổi danh sách siêu cạnh thành Ma trận H
    num_edges = len(hyperedges)
    H = torch.zeros((num_nodes, num_edges))
    for edge_idx, nodes in enumerate(hyperedges):
        for node in nodes:
            H[node, edge_idx] = 1.0
            
    return H


def piece_movement_edges(board):
    """One edge per occupied square, sorted by source square.

    Destinations are legal with that piece's color hypothetically to move.
    Opposite-side en passant is cleared. Enemy kings are never capturable.
    Promotions share a destination; their four actions remain distinct in policy.
    Immobile pieces retain singleton edges. Empty squares remain graph nodes.
    """
    import chess
    if board.chess960:
        raise ValueError("Only standard chess is supported")
    edges = {square: {square} for square in sorted(board.piece_map())}
    for color in (chess.WHITE, chess.BLACK):
        view = board.copy(stack=False)
        view.turn = color
        if color != board.turn:
            view.ep_square = None
        for move in view.generate_legal_moves():
            if view.piece_type_at(move.to_square) != chess.KING:
                edges[move.from_square].add(move.to_square)
    return edges


def create_chess_hyperedges(board=None):
    """64 square nodes; exactly one movement hyperedge per existing piece."""
    import chess
    board = chess.Board() if board is None else board
    edges = piece_movement_edges(board)
    H = torch.zeros((64, len(edges)))
    for index, nodes in enumerate(edges.values()):
        H[sorted(nodes), index] = 1.
    return H
