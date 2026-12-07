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
GAME_PATH='/lud/board/space/line/Score Four.lud'


class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'ScoreFour')
        ensure_jvm(jar,work,jvm)
        self.Context=jpype.JClass('other.context.Context')
        self.Trial=jpype.JClass('other.trial.Trial')
        self.game=jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH)
        self.site_type=self.game.board().defaultSite()
        self.jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest()
        self.forced_passes=0

    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game)); self.game.start(ctx); return ctx

    def mapping(self):
        if hasattr(self,'_sites'):return self._sites
        cells=self.game.board().topology().cells();levels=sorted({round(float(cells.get(i).centroid().y),5) for i in range(16)})
        rows=[sorted((float(cells.get(i).centroid().x),i) for i in range(16)
              if round(float(cells.get(i).centroid().y),5)==level) for level in levels]
        if len(rows)!=4 or any(len(row)!=4 for row in rows):raise AssertionError('Expected4x4 base')
        mapping=[None]*16
        for y,row in enumerate(rows):
            for x,(_,i) in enumerate(row):mapping[i]=y*4+x
        self._sites=mapping;return mapping

    def moves(self,ctx):
        result={};moves=self.game.moves(ctx).moves();mapping=self.mapping()
        for i in range(int(moves.size())):
            move=moves.get(i);name=move_name(mapping[int(move.to())])
            if name in result:raise AssertionError('Duplicate column move')
            result[name]=move
        return result

    def assert_position(self,board,ctx):
        container=ctx.containerState(0);points=[0]*64
        for site,column in enumerate(self.mapping()):
            h=int(container.sizeStack(site,self.site_type))
            if h!=board.heights[column]:raise AssertionError('Stack height mismatch')
            for z in range(h):points[16*z+column]=int(container.who(site,z,self.site_type))
        # Ludii resolves a full line-free board via TWO forced pass moves.
        # They have no decision and are collapsed by the Python adapter.
        if board.outcome() is not None and board.outcome().winner is None:
            for _ in range(2):
                if ctx.trial().over():break
                moves=self.game.moves(ctx).moves()
                if moves.size()!=1 or not moves.get(0).isPass():raise AssertionError('Expected forced full-board pass')
                self.game.apply(ctx,moves.get(0));self.forced_passes+=1
        terminal=bool(ctx.trial().over())
        if tuple(points)!=board.points:raise AssertionError('Stone/level mismatch')
        if terminal!=(board.outcome() is not None):raise AssertionError('Terminal mismatch')
        if not terminal:
            if int(ctx.state().mover())!=board.player:raise AssertionError('Mover mismatch')
            if set(self.moves(ctx))!=set(board.legal_moves):raise AssertionError('Legal moves mismatch')
        else:
            ranks=list(ctx.trial().ranking());winner=None if ranks[1]==ranks[2] else ranks[1]<ranks[2]
            if winner!=board.outcome().winner:raise AssertionError('Winner mismatch')

    def compare(self,games=100,plies=64,seed=1729):
        rng=random.Random(seed);checked=terminal=draws=0
        for _ in range(games):
            board=Board();ctx=self.start()
            for _ in range(plies):
                self.assert_position(board,ctx);checked+=1
                if board.outcome() is not None:break
                name=rng.choice(list(board.legal_moves));self.game.apply(ctx,self.moves(ctx)[name]);board.push(name)
            self.assert_position(board,ctx)
            if board.outcome():terminal+=1;draws+=board.outcome().winner is None
        return dict(games=games,positions_checked=checked,terminal_games=terminal,draws=draws,seed=seed,jar_sha256=self.jar_sha256)

    def compare_draw(self):
        # Locally generated legal witness, NOT downloaded human/puzzle data.
        columns=[13,15,13,15,15,14,14,14,13,13,15,12,14,12,12,12,11,11,11,10,10,9,9,10,9,8,8,10,7,9,7,8,7,8,6,7,6,6,11,5,5,5,6,4,5,4,4,3,3,4,2,2,2,1,2,1,1,3,0,0,1,0,0,3]
        board=Board();ctx=self.start()
        for col in columns:
            self.assert_position(board,ctx);name=move_name(col);self.game.apply(ctx,self.moves(ctx)[name]);board.push(name)
        self.assert_position(board,ctx)
        return dict(plies=64,result=board.outcome().result(),ranking=list(ctx.trial().ranking()),forced_passes_collapsed=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jar',type=Path);parser.add_argument('--jvm')
    parser.add_argument('--games',type=int,default=100);parser.add_argument('--plies',type=int,default=64)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--draw-fixture',action='store_true')
    args=parser.parse_args();oracle=LudiiOracle(args.jar,args.jvm);report=oracle.compare(args.games,args.plies)
    if args.draw_fixture:report['draw_fixture']=oracle.compare_draw()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
