from .rules import Board
class OthelloEnvironment:
    def __init__(self,board=None):self.board=board.copy() if board else Board()
    def observe(self):return {'points':self.board.points,'turn':self.board.turn,'moves':self.board.legal_moves,'history':self.board.moves}
    def reset(self):self.board=Board();return self.observe()
    def step(self,move):self.board.push(move);return self.observe(),self.board.outcome()
