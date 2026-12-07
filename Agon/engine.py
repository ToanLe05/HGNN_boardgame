"""Bounded deterministic negamax teacher; no fabricated numeric value labels.

Terminal-only ±1000 establishes a depth-limited forced result. Nonterminal
heuristic evaluations may choose policy labels but leave value=None.
"""
import argparse
import json
from pathlib import Path
from .rules import owner,restore
from .topology import RINGS,CENTER,INNER


def heuristic(board):
    score=0.
    for site,piece in enumerate(board.points):
        if not piece: continue
        sign=1 if owner(piece)==board.player else -1
        score+=sign*((5-RINGS[site])*(2 if piece>=3 else 1)
                     + (8 if site==CENTER else 0) - (3 if site in board.captured else 0))
    return score


class SearchTeacher:
    def __init__(self,depth=2,max_nodes=10000):
        if type(depth) is not int or depth<1 or type(max_nodes) is not int or max_nodes<1:
            raise ValueError('Positive integer depth and node budget required')
        self.depth,self.max_nodes=depth,max_nodes

    def label(self,board):
        if board.outcome() is not None: raise ValueError('Need a nonterminal position')
        nodes=0
        def search(position,depth,alpha,beta):
            nonlocal nodes
            nodes+=1
            if nodes>self.max_nodes: raise RuntimeError('Teacher search budget exhausted; no partial label emitted')
            outcome=position.outcome()
            if outcome is not None:
                return 0. if outcome.winner is None else 1000. if outcome.winner==position.turn else -1000.
            if depth==0: return heuristic(position)
            best=-float('inf')
            for move in position.legal_moves:
                score=-search(position.successor(move),depth-1,-beta,-alpha)
                best=max(best,score); alpha=max(alpha,score)
                if alpha>=beta: break
            return best
        best=-float('inf'); choice=None
        for move in board.legal_moves:
            score=-search(board.successor(move),self.depth-1,-float('inf'),float('inf'))
            if score>best: best,choice=score,move
        return dict(target=choice,value=1 if best>=1000 else -1 if best<=-1000 else None,
            teacher='bounded_negamax_v1',teacher_score=best,teacher_depth=self.depth,teacher_nodes=nodes,
            teacher_score_is_value=False)


def main():
    from .supervised import read_rows
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--positions',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--depth',type=int,default=2)
    parser.add_argument('--max-nodes',type=int,default=10000)
    args=parser.parse_args(); teacher=SearchTeacher(args.depth,args.max_nodes)
    rows=[dict(row,**teacher.label(restore(row['observation']))) for row in read_rows(args.positions)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__': main()
