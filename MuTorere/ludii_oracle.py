"""Optional independent live Ludii comparison; never imported by core pipeline.

Uses the existing project JAR. JVM is started only on explicit runtime creation;
portable runtime/cache/temp/home are kept under AI-Work when configured here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from .rules import Board,move_name

PROJECT_ROOT=Path(__file__).resolve().parent.parent
GAME_PATH='/lud/board/space/blocking/Mu Torere.lud'


class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'MuTorere')
        ensure_jvm(jar,work,jvm)
        self.Context=jpype.JClass('other.context.Context')
        self.Trial=jpype.JClass('other.trial.Trial')
        options=jpype.JClass('java.util.ArrayList')();options.add('Board/Wheel Shape');options.add('Play Rules/Adjacent Enemy to Centre')
        self.game=jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH,options)
        self.site_type=self.game.board().defaultSite()
        self.jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest()

    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game)); self.game.start(ctx); return ctx

    def moves(self,ctx):
        result={}; moves=self.game.moves(ctx).moves()
        for i in range(int(moves.size())):
            move=moves.get(i); name=move_name(int(move.from_()),int(move.to()))
            if name in result: raise AssertionError('Ludii has duplicate endpoint candidates')
            result[name]=move
        return result

    def assert_position(self,board,ctx):
        container=ctx.containerState(0)
        pieces=tuple(int(container.what(i,self.site_type)) for i in range(9))
        terminal=bool(ctx.trial().over())
        if pieces!=board.points or (not terminal and int(ctx.state().mover())!=board.player):raise AssertionError('State/mover mismatch')
        if not terminal and set(self.moves(ctx))!=set(board.legal_moves):
            raise AssertionError(f'Legal mismatch after {list(board.moves)}: only Ludii={set(self.moves(ctx))-set(board.legal_moves)}, only Python={set(board.legal_moves)-set(self.moves(ctx))}')
        if terminal!=(board.outcome() is not None): raise AssertionError('Terminal mismatch')
        if terminal:
            ranking=list(ctx.trial().ranking())
            winner=None if ranking[1]==ranking[2] else ranking[1]<ranking[2]
            if winner!=board.outcome().winner: raise AssertionError('Winner mismatch')

    def compare(self,games=4,plies=200,seed=1729):
        if games<1 or plies<1: raise ValueError('Positive budgets required')
        rng=random.Random(seed); checked=terminal=0
        for _ in range(games):
            board=Board(); ctx=self.start()
            for _ in range(plies):
                self.assert_position(board,ctx); checked+=1
                if board.outcome() is not None: terminal+=1; break
                name=rng.choice(list(board.legal_moves))
                self.game.apply(ctx,self.moves(ctx)[name]); board.push(name)
            self.assert_position(board,ctx)
        return dict(games=games,positions_checked=checked,
                    terminal_games=terminal,seed=seed,plies_budget=plies,jar_sha256=self.jar_sha256)

    def exhaustive(self):
        from collections import deque
        from .topology import NEIGHBORS
        ctx=self.start();vertices=self.game.board().topology().vertices()
        # Validate graph independently from Ludii's compiled board.
        adjacency=[]
        for i in range(9):adjacency.append(tuple(sorted(int(v.index()) for v in vertices.get(i).adjacent())))
        if tuple(adjacency)!=NEIGHBORS:raise AssertionError('Topology mismatch')
        pending=deque([(Board(),ctx)]);seen={Board().position_key()};edges=terminal=0
        while pending:
            b,c=pending.popleft();self.assert_position(b,c)
            if b.outcome() is not None:terminal+=1;continue
            for name,move in self.moves(c).items():
                child=self.Context(c);self.game.apply(child,move);after=b.successor(name);self.assert_position(after,child);edges+=1
                if after.position_key() not in seen:seen.add(after.position_key());pending.append((after,child))
        return dict(reachable_states=len(seen),transitions=edges,terminal_states=terminal,
                    topology_verified=True,jar_sha256=self.jar_sha256,ruleset='Wheel Shape / Adjacent Enemy to Centre')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jar',type=Path)
    parser.add_argument('--jvm')
    parser.add_argument('--games',type=int,default=4)
    parser.add_argument('--plies',type=int,default=200)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--exhaustive',action='store_true')
    args=parser.parse_args(); oracle=LudiiOracle(args.jar,args.jvm)
    report=oracle.exhaustive() if args.exhaustive else oracle.compare(args.games,args.plies)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
