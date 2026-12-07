"""Hex environment retaining root and full move history."""
from .rules import Board
from .encoding import board_to_tensor
from .hypergraphs import create_hex_hyperedges
from .actions import legal_candidates,encode_candidates


class HexEnvironment:
    def __init__(self,board=None):
        self.board=Board() if board is None else board.copy()
        if self.board.size>13:raise ValueError('HGNN Hex representation supports size 2..13')
    def reset(self,board=None):
        self.board=Board() if board is None else board.copy()
        if self.board.size>13:raise ValueError('HGNN Hex representation supports size 2..13')
        return self.observe()
    def outcome(self): return self.board.outcome()
    def observe(self):
        moves=legal_candidates(self.board)
        return dict(state=board_to_tensor(self.board),H=create_hex_hyperedges(self.board),
                    moves=moves,candidates=encode_candidates(self.board,moves))
    def step(self,move,return_observation=True):
        self.board.push(move)
        return self.observe() if return_observation else None,self.outcome()
