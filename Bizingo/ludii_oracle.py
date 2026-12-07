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


PROJECT_ROOT=Path(__file__).resolve().parent.parent
GAME_PATH='/lud/board/war/custodial/Bizingo.lud'


class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'Bizingo')
        ensure_jvm(jar,work,jvm)
        self.Context=jpype.JClass('other.context.Context')
        self.Trial=jpype.JClass('other.trial.Trial')
        self.game=jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH)
        self.site_type=self.game.board().defaultSite()
        self.jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest()
        self.forced_passes=0

    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game)); self.game.start(ctx); return ctx

    def moves(self,ctx):
        from .rules import move_name
        result={};moves=self.game.moves(ctx).moves()
        for i in range(moves.size()):
            move=moves.get(i)
            if move.isPass():raise AssertionError('Unexpected pass for a non-full Bizingo army')
            name=move_name(int(move.from_()),int(move.to()))
            if name in result:raise AssertionError('Duplicate from-to move')
            result[name]=move
        return result

    def assert_position(self,b,ctx):
        from .topology import N
        actual=tuple(int(ctx.containerState(0).what(i,self.site_type)) for i in range(N))
        if actual!=b.points:raise AssertionError('Piece/captain mismatch')
        terminal=bool(ctx.trial().over());outcome=b.outcome()
        if terminal!=(outcome is not None):raise AssertionError('Terminal mismatch')
        if terminal:
            ranks=list(ctx.trial().ranking())
            winner=None if ranks[1]==ranks[2] else ranks[1]<ranks[2]
            if winner!=outcome.winner:raise AssertionError('Winner mismatch')
        elif int(ctx.state().mover())!=b.player or set(self.moves(ctx))!=set(b.legal_moves):
            raise AssertionError('Mover/legal move set mismatch')

    def custom_start(self,b):
        """Change setup only, retaining the official game's play/end clauses."""
        import re,jpype
        from .topology import N
        source=(Path(__file__).parent/'Bizingo.lud').read_text(encoding='utf-8')
        setup=' '.join('(place "'+name+'" (sites {'+' '.join(str(i) for i,p in enumerate(b.points) if p==piece)+'}))'
            for piece,name in [(1,'Thrall1'),(2,'Thrall2'),(3,'Jarl1'),(4,'Jarl2')] if piece in b.points)
        begin=source.index('(start {');depth=0;quoted=False
        for end in range(begin,len(source)):
            ch=source[end]
            if ch=='"' and (end==0 or source[end-1]!='\\'):quoted=not quoted
            if not quoted:
                depth+=(ch=='(')-(ch==')')
                if depth==0:break
        source=source[:begin]+'(start {'+setup+'})'+source[end+1:]
        self.work=PROJECT_ROOT/'outputs/cache/java/Bizingo';self.work.mkdir(parents=True,exist_ok=True)
        path=self.work/'fixture.lud';path.write_text(source)
        self.game=jpype.JClass('other.GameLoader').loadGameFromFile(jpype.JClass('java.io.File')(str(path)))
        self.site_type=self.game.board().defaultSite()
        ctx=self.start()
        if not b.turn:
            ctx.state().setMover(2);ctx.state().setNext(1);ctx.state().setPrev(1)
        return ctx

    def compare(self,games=4,plies=400,seed=1729):
        from .rules import Board
        rng=random.Random(seed);checked=captured=suicides=finished=multi=0
        for _ in range(games):
            b=Board();ctx=self.start()
            for _ in range(plies):
                self.assert_position(b,ctx);checked+=1
                if b.outcome():finished+=1;break
                move=rng.choice(b.legal_moves);_,victims,suicide=b.resolve(move)
                captured+=len(victims);suicides+=bool(suicide);multi+=len(victims)>1
                self.game.apply(ctx,self.moves(ctx)[move]);b.push(move)
            self.assert_position(b,ctx)
        return dict(games=games,positions=checked,captures=captured,suicides=suicides,multi_captures=multi,finished=finished,seed=seed,plies=plies,jar_sha256=self.jar_sha256,scope='official bundled Ludii Bizingo movement, captures, ownership, legal sets and terminal outcomes; max-turn adjudication not copied')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=4);p.add_argument('--plies',type=int,default=400);p.add_argument('--output',type=Path)
    a=p.parse_args();r=LudiiOracle().compare(a.games,a.plies)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
