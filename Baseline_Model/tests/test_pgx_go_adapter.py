from pathlib import Path
import importlib.util,unittest
BASE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('go_adapter',BASE/'PGXGo9x9/run.py')
go=importlib.util.module_from_spec(spec);spec.loader.exec_module(go)

class NativeGoTests(unittest.TestCase):
    def test_two_passes_white_wins_by_komi(self):
        board=go.Board();board.push('pass');self.assertIsNone(board.outcome())
        board.push('pass');self.assertFalse(board.outcome().winner);self.assertEqual([],board.legal_moves)
    def test_copy_does_not_change_root(self):
        root=go.Board();child=root.copy();child.push('0')
        self.assertEqual((),root.moves);self.assertEqual(('0',),child.moves)
        self.assertEqual(0,root.points[0]);self.assertEqual(1,child.points[0])
    def test_project_multi_stone_suicide_is_native_incompatible(self):
        import jax.numpy as jnp
        from Go.rules import Board as ProjectBoard,point_name
        from pgx._src.games.go import Game
        # Two-stone self-capture is legal in Tromp–Taylor when it changes position.
        setup=[(40,1)]+[(p,-1) for p in [31,39,49,32,42,50]]
        board=ProjectBoard(size=9,setup=setup)
        move=point_name(41,9);self.assertIn(move,board.legal_moves)
        ids=[0]*81;seen=set()
        for pos,color in setup:
            if pos in seen:continue
            group={pos};todo=[pos]
            while todo:
                here=todo.pop()
                for adj in board.neighbors[here]:
                    if board.points[adj]==color and adj not in group:group.add(adj);todo.append(adj)
            seen.update(group)
            for stone in group:ids[stone]=color*(min(group)+1)
        game=Game(size=9);native=game.init()._replace(board=jnp.array(ids,dtype=jnp.int32))
        self.assertFalse(bool(game.legal_action_mask(native)[41]))
        board.push(move);self.assertEqual(0,board.points[40]);self.assertEqual(0,board.points[41])

if __name__=='__main__':unittest.main()
