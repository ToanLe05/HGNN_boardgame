"""Bridge native Hex boards to the paper's duelling GraphSAGE model."""

from itertools import combinations
from types import SimpleNamespace

import torch

from Hex.rules import move_site
from Hex.topology import neighbors


def graph_input(board):
    """Encode the connection game as the author's switch/delete graph."""
    size = board.size
    low, high = -2, -1
    graph = {cell: set(adjacent) for cell, adjacent in enumerate(neighbors(size))}
    graph[low] = set(range(size))
    graph[high] = set(range(size * (size - 1), size * size))
    for terminal in (low, high):
        for cell in graph[terminal]:
            graph[cell].add(terminal)
            graph[cell].difference_update(graph[terminal])

    for cell, piece in enumerate(board.points):
        if piece == 2:
            for other in graph.pop(cell):
                graph[other].remove(cell)

    for cell, piece in enumerate(board.points):
        if piece == 1:
            adjacent = graph.pop(cell)
            for other in adjacent:
                graph[other].remove(cell)
            for a, b in combinations(sorted(adjacent), 2):
                graph[a].add(b)
                graph[b].add(a)

    for terminal in (low, high):
        for cell in graph[terminal]:
            if cell >= 0:
                graph[cell].difference_update(graph[terminal])

    cells = tuple(cell for cell, piece in enumerate(board.points) if piece == 0)
    x = torch.tensor(
        [(cell in graph[low], cell in graph[high], board.turn) for cell in cells],
        dtype=torch.float32,
    )
    indices = {cell: index for index, cell in enumerate(cells)}
    edges = [(indices[cell], indices[other]) for cell in cells for other in sorted(graph[cell]) if other >= 0]
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    return x, edge_index, indices


class GNNHexPolicy:
    def __init__(self, seed):
        from .upstream.GN0.models import get_pre_defined

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        # The GNN-S configuration from the author's README.
        args = SimpleNamespace(num_layers=10, hidden_channels=35, num_head_layers=2,
                               norm=False, noisy_dqn=False, noisy_sigma0=0)
        self.model = get_pre_defined("modern_two_headed", args).eval()
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())

    def select(self, board, legal):
        x, edge_index, indices = graph_input(board)
        if len(indices) != len(legal):
            raise ValueError("The graph must include one node per legal placement in no-swap Hex")
        # The upstream forward registers a gradient hook for its explanations.
        with torch.enable_grad():
            scores = self.model(x, edge_index).detach().reshape(-1)
        if scores.numel() != len(indices) or not torch.isfinite(scores).all():
            raise RuntimeError("Invalid GNN-Hex action values")
        rank = [indices[move_site(move, board.size)] for move in legal]
        return legal[scores[rank].argmax().item()]

