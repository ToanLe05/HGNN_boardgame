"""MiniHexchess environment retaining root and full move history."""
from .rules import Board
from .encoding import board_to_tensor
from .hypergraphs import create_mini_hexchess_hyperedges
from .actions import legal_candidates,encode_candidates


class MiniHexchessEnvironment:
    def __init__(self,board=None): self.board=Board() if board is None else board.copy()
    def reset(self,board=None):
        self.board=Board() if board is None else board.copy()
        return self.observe()
    def outcome(self): return self.board.outcome()
    def observe(self):
        moves=legal_candidates(self.board)
        return dict(state=board_to_tensor(self.board),H=create_mini_hexchess_hyperedges(self.board),
                    moves=moves,candidates=encode_candidates(self.board,moves))
    def step(self,move,return_observation=True):
        self.board.push(move)
        return self.observe() if return_observation else None,self.outcome()
