"""Differential rules tests, including documented native draw discrepancy."""
from pathlib import Path
import random,sys,unittest
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE.parent),str(BASE/'AlphaZeroGeneralCheckpoint/upstream')]
from Othello.rules import Board
from othello.OthelloGame import OthelloGame

class OthelloBridgeTests(unittest.TestCase):
    def test_native_transition_equivalence(self):
        game=OthelloGame(6);passes=0;ties=0
        for seed in range(100):
            rng=random.Random(seed);board=Board();native=game.getInitBoard();player=1
            np.testing.assert_array_equal(np.array(board.points).reshape(6,6),native)
            while board.outcome() is None:
                expected={36 if m=='pass' else int(m) for m in board.legal_moves}
                self.assertEqual(expected,set(np.flatnonzero(game.getValidMoves(native,player))))
                move=rng.choice(board.legal_moves);passes+=move=='pass'
                native,player=game.getNextState(native,player,36 if move=='pass' else int(move))
                board.push(move)
                np.testing.assert_array_equal(np.array(board.points).reshape(6,6),native)
                self.assertEqual(1 if board.turn else -1,player)
            result=board.outcome()
            if result.winner is None:
                ties+=1
                self.assertEqual(-1,game.getGameEnded(native,1))
                self.assertEqual(-1,game.getGameEnded(native,-1))
            else:self.assertEqual(1 if result.winner==(player==1) else -1,game.getGameEnded(native,player))
        self.assertGreater(passes,0);self.assertGreater(ties,0)
    def test_tied_terminal_is_true_draw_in_project(self):
        board=Board(points=[1]*18+[-1]*18)
        self.assertIsNone(board.outcome().winner)
        self.assertEqual([],board.legal_moves)
    def test_illegal_move_does_not_mutate(self):
        b=Board();before=b.snapshot()
        with self.assertRaises(ValueError):b.push('pass')
        self.assertEqual(before,b.snapshot())

if __name__=='__main__':unittest.main()
