"""Optional differential oracle: independent python-shogi legal moves/SFEN/check.

This verifies physical movement, not JSA declaration/500-ply/replay protocol.
Install requirements-oracle.txt; no oracle dependency is imported in training.
"""
import argparse
import json
import random
from .rules import Board,parse_move


def verify(games=8,max_plies=150,seed=1729):
    import shogi
    if games<1 or max_plies<1: raise ValueError('Positive budgets required')
    rng=random.Random(seed); positions=captures=drops=promotions=checks=0
    for _ in range(games):
        board=Board(); oracle=shogi.Board()
        for _ in range(max_plies):
            expected={move.usi() for move in oracle.legal_moves}
            actual=set(board.engine_moves)
            if actual!=expected:
                raise AssertionError(dict(sfen=board.sfen,missing=sorted(expected-actual),extra=sorted(actual-expected)))
            if board.sfen!=oracle.sfen() or board.is_check()!=oracle.is_check():
                raise AssertionError('SFEN/check mismatch')
            positions+=1; checks+=board.is_check()
            if board.outcome() is not None: break
            move=rng.choice(sorted(actual)); _,target,drop,promote=parse_move(move)
            captures+=target in board.pieces; drops+=bool(drop); promotions+=promote
            board.push(move); oracle.push_usi(move)
    return dict(games=games,max_plies=max_plies,seed=seed,positions=positions,captures=captures,
                drops=drops,promotions=promotions,checked_positions=checks,mismatches=0,
                scope='physical legal moves + SFEN + check, not JSA end protocols')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=int,default=8); p.add_argument('--max-plies',type=int,default=150)
    p.add_argument('--seed',type=int,default=1729); args=p.parse_args()
    print(json.dumps(verify(args.games,args.max_plies,args.seed),indent=2))


if __name__=='__main__': main()
