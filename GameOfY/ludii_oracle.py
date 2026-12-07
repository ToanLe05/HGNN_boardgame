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
from .rules import Board

PROJECT_ROOT=Path(__file__).resolve().parent.parent
GAME_PATH='/lud/board/space/connection/Y.lud'


class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None,size=11):
        if type(size) is not int or not 3<=size<=19:raise ValueError('Ludii oracle supports sizes 3..19')
        self.size=size
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'GameOfY')
        ensure_jvm(jar,work,jvm)
        self.Context=jpype.JClass('other.context.Context')
        self.Trial=jpype.JClass('other.trial.Trial')
        options=jpype.JClass('java.util.ArrayList')();options.add(f'Board Size/{size}');options.add('End Rules/Standard')
        self.game=jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH,options)
        self.site_type=self.game.board().defaultSite()
        self.jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest()
        mapping=self.mapping(None);cells=self.game.board().topology().cells();board=Board(size=size)
        for i,site in enumerate(mapping):
            actual={mapping[int(v.index())] for v in cells.get(i).adjacent()}
            if actual!=set(board.neighbors[site]):raise AssertionError('Ludii adjacency mismatch')

    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game)); self.game.start(ctx); return ctx

    def mapping(self,ctx):
        if hasattr(self,'_sites'):return self._sites
        cells=self.game.board().topology().cells();coords=[]
        # Infer triangle rows from actual cell centroid levels, no site-order assumption.
        levels=sorted({round(float(cells.get(i).centroid().y),5) for i in range(int(cells.size()))})
        rows=[]
        for level in levels:
            rows.append(sorted((float(cells.get(i).centroid().x),i) for i in range(int(cells.size()))
                               if round(float(cells.get(i).centroid().y),5)==level))
        if len(rows[0])!=1:rows=rows[::-1]
        if [len(a) for a in rows]!=list(range(1,self.size+1)):raise AssertionError('Unexpected Ludii triangle geometry')
        mapping=[None]*int(cells.size())
        for r,row in enumerate(rows):
            for c,(_,i) in enumerate(row):mapping[i]=r*(r+1)//2+c
        self._sites=mapping;return mapping

    def moves(self,ctx):
        result={};moves=self.game.moves(ctx).moves();mapping=self.mapping(ctx);board=Board(size=self.size)
        for i in range(int(moves.size())):
            move=moves.get(i);name=board.names[mapping[int(move.to())]]
            if name in result:raise AssertionError('Duplicate move')
            result[name]=move
        return result

    def assert_position(self,board,ctx):
        mapping=self.mapping(ctx);container=ctx.containerState(0);pieces=[0]*len(board.points)
        for i,site in enumerate(mapping):pieces[site]=int(container.who(i,self.site_type))
        terminal=bool(ctx.trial().over())
        if tuple(pieces)!=board.points:raise AssertionError('Stone ownership mismatch')
        if not terminal and int(ctx.state().mover())!=board.player:raise AssertionError('Mover mismatch')
        if terminal!=(board.outcome() is not None):raise AssertionError('Termination mismatch')
        if not terminal and set(self.moves(ctx))!=set(board.legal_moves):raise AssertionError('Legal moves mismatch')
        if terminal:
            ranks=list(ctx.trial().ranking());winner=ranks[1]<ranks[2]
            if winner!=board.outcome().winner:raise AssertionError('Winner mismatch')

    def compare(self,games=12,plies=200,seed=1729):
        rng=random.Random(seed);checked=terminal=0
        for _ in range(games):
            board=Board(size=self.size);ctx=self.start()
            for _ in range(plies):
                self.assert_position(board,ctx);checked+=1
                if board.outcome() is not None:terminal+=1;break
                name=rng.choice(list(board.legal_moves));self.game.apply(ctx,self.moves(ctx)[name]);board.push(name)
            self.assert_position(board,ctx)
        return dict(games=games,size=self.size,variant='triangle/no pie',topology_verified=True,
                    positions_checked=checked,terminal_games=terminal,seed=seed,jar_sha256=self.jar_sha256)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jar',type=Path);parser.add_argument('--jvm');parser.add_argument('--size',type=int,default=11)
    parser.add_argument('--games',type=int,default=8);parser.add_argument('--plies',type=int,default=400)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=LudiiOracle(args.jar,args.jvm,size=args.size).compare(args.games,args.plies)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
