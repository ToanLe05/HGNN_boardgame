"""Standard chess environment retaining the full move stack for draw rules.

Explicit draw claims are temporarily disabled in every mode.
"""
import chess
from . import rules
from .actions import encode_candidates, legal_candidates, CLAIM_DRAW
from .encoding import board_to_tensor, repetition_counts
from .hypergraphs import create_chess_hyperedges


class ChessEnvironment:
    def __init__(self, board=None):
        self.reset(board)

    def reset(self, board=None):
        if board is not None and board.chess960:
            raise ValueError("Only standard chess is supported")
        self.board = chess.Board() if board is None else board.copy(stack=True)
        self.claimed_draw = False
        return self.observe()

    def outcome(self):
        if self.claimed_draw:
            reason = (chess.Termination.FIFTY_MOVES if self.board.can_claim_fifty_moves()
                      else chess.Termination.THREEFOLD_REPETITION)
            return chess.Outcome(reason, None)
        return self.board.outcome(claim_draw=False)

    def observe(self):
        moves = [] if self.outcome() is not None else legal_candidates(self.board)
        return {"state": board_to_tensor(self.board), "H": create_chess_hyperedges(self.board),
                "moves": moves, "candidates": encode_candidates(self.board, moves),
                "repetition_counts": dict(repetition_counts(self.board))}

    def step(self, move, return_observation=True):
        if self.outcome() is not None:
            raise ValueError("Game has ended")
        if move == CLAIM_DRAW:
            self.claim_draw()
            return (self.observe() if return_observation else None), self.outcome()
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move: {move}")
        self.board.push(move)
        return (self.observe() if return_observation else None), self.outcome()

    def claim_draw(self):
        if not rules.DRAW_CLAIMS_ENABLED:
            raise ValueError("Draw claims are globally disabled")
        if self.outcome() is not None or not self.board.can_claim_draw():
            raise ValueError("No draw claim is available")
        self.claimed_draw = True
        return self.outcome()
