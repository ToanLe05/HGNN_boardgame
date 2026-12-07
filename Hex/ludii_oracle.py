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
from .rules import Board,move_name,move_site

PROJECT_ROOT=Path(__file__).resolve().parent.parent
GAME_PATH='/lud/board/space/connection/Hex.lud'


class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None,size=13):
        if type(size) is not int or not 3<=size<=19:raise ValueError('Ludii oracle supports sizes 3..19')
        self.size=size
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'Hex')
        ensure_jvm(jar,work,jvm)
        self.Context=jpype.JClass('other.context.Context')
        self.Trial=jpype.JClass('other.trial.Trial')
        options=jpype.JClass('java.util.ArrayList')();options.add(f'Board Size/{size}x{size}');options.add('Swap Rules/On');options.add('End Rules/Standard')
        self.game=jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH,options)
        self.site_type=self.game.board().defaultSite()
        self.jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest()
        from .topology import neighbors
        mapping=self.mapping(None);cells=self.game.board().topology().cells()
        for i,site in enumerate(mapping):
            actual={mapping[int(v.index())] for v in cells.get(i).adjacent()}
            if actual!=set(neighbors(size)[site]):raise AssertionError('Ludii cell adjacency mismatch')

    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game)); self.game.start(ctx); return ctx

    def mapping(self,ctx):
        if hasattr(self,'_sites'):return self._sites
        cells=self.game.board().topology().cells();coords=[]
        for i in range(int(cells.size())):
            pt=cells.get(i).centroid();x,y=float(pt.x),float(pt.y)
            r=round((y/(3**.5/2)+x/1.5)/2);c=self.size-1-round((y/(3**.5/2)-x/1.5)/2)
            coords.append(r*self.size+c)
        if sorted(coords)!=list(range(self.size**2)):raise AssertionError('Nonbijective geometry')
        self._sites=coords
        return coords

    def moves(self,ctx):
        result={};moves=self.game.moves(ctx).moves();mapping=self.mapping(ctx)
        swapped=int(ctx.state().playerToAgent(1))==2
        for i in range(int(moves.size())):
            move=moves.get(i)
            if move.isSwap():name='swap'
            else:
                site=mapping[int(move.to())];r,c=divmod(site,self.size)
                name=move_name(c*self.size+r if swapped else site,self.size)
            if name in result:raise AssertionError('Duplicate move')
            result[name]=move
        return result

    def assert_position(self,board,ctx):
        mapping=self.mapping(ctx);container=ctx.containerState(0);pieces=[0]*(self.size**2)
        swapped=int(ctx.state().playerToAgent(1))==2
        for i,site in enumerate(mapping):
            p=int(container.what(i,self.site_type))
            if swapped:
                r,c=divmod(site,self.size);site=c*self.size+r;p=3-p if p else 0
            pieces[site]=p
        terminal=bool(ctx.trial().over())
        if tuple(pieces)!=board.points:raise AssertionError('Stone mismatch')
        if not terminal and int(ctx.state().playerToAgent(ctx.state().mover()))!=board.player:raise AssertionError('Player mismatch')
        if terminal!=(board.outcome() is not None):raise AssertionError('Termination mismatch')
        if not terminal and set(self.moves(ctx))!=set(board.legal_moves):raise AssertionError('Legal moves mismatch')
        if terminal:
            ranks=list(ctx.trial().ranking());winner=(ranks[2]<ranks[1]) if swapped else (ranks[1]<ranks[2])
            if winner!=board.outcome().winner:raise AssertionError(f'Winner mismatch {ranks}, swapped={swapped}')

    def compare(self,games=8,plies=400,seed=1729):
        rng=random.Random(seed);checked=terminal=swaps=0
        for index in range(games):
            board=Board(size=self.size);ctx=self.start()
            for _ in range(plies):
                self.assert_position(board,ctx);checked+=1
                if board.outcome() is not None:terminal+=1;break
                name='swap' if index%2==0 and 'swap' in board.legal_moves else rng.choice(list(board.legal_moves))
                swaps+=name=='swap';self.game.apply(ctx,self.moves(ctx)[name]);board.push(name)
            self.assert_position(board,ctx)
        return dict(games=games,size=self.size,topology_verified=True,positions_checked=checked,terminal_games=terminal,swap_games=swaps,
                    seed=seed,jar_sha256=self.jar_sha256)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jar',type=Path);parser.add_argument('--jvm');parser.add_argument('--size',type=int,default=13)
    parser.add_argument('--games',type=int,default=8);parser.add_argument('--plies',type=int,default=400)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=LudiiOracle(args.jar,args.jvm,size=args.size).compare(args.games,args.plies)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
