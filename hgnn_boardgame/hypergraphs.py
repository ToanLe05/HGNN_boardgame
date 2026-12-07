"""Game-independent geometric incidence matrices."""
import torch

def auto_generate_H_from_tensor(rows, cols):
    """Build geometric H from integer dimensions, not from a tensor or learning.

    Compatibility name: rows, columns and 3x3 windows; not the default chess H.
    """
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


