"""Independent Ludii movement oracle, collapsing its promotion selection subturn."""
from pathlib import Path
import argparse,hashlib,json,math,random
import numpy as np
from .rules import Board,NAMES
ROOT=Path(__file__).resolve().parents[1]
class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        self.jar=Path(jar or ROOT/'LudiiPythonAI/Ludii.jar').resolve();ensure_jvm(self.jar,work,jvm)
        self.game=jpype.JClass('other.GameLoader').loadGameFromName('/lud/board/war/replacement/checkmate/chess/Mini Hexchess.lud')
        self.Context=jpype.JClass('other.context.Context');self.Trial=jpype.JClass('other.trial.Trial');self.site=self.game.board().defaultSite()
        self.codes={0:''};letters={'King':'K','Queen':'Q','Rook':'R','Bishop':'B','Knight':'N','Pawn':'P'}
        for index,piece in enumerate(self.game.equipment().components()):
            if not piece or int(piece.owner())not in (1,2):continue
            name=str(piece.name());letter=next(v for k,v in letters.items() if name.startswith(k))
            self.codes[index]=letter if int(piece.owner())==1 else letter.lower()
        ctx=self.start();native=Board();cells=self.game.board().topology().cells()
        actual=np.array([(float(c.centroid().x),float(c.centroid().y)) for c in cells]);actual-=actual.mean(axis=0)
        distances=np.linalg.norm(actual[:,None]-actual[None,:],axis=-1);step=distances[distances>1e-8].min();actual/=step
        pair=np.argwhere(np.isclose(distances,step))[0];vector=actual[pair[1]]-actual[pair[0]];angle=math.atan2(vector[1],vector[0])
        axial=np.array([(ord(n[0])-97-3,3-(int(n[1:])-1)) for n in NAMES]);expected=np.column_stack((axial[:,0]+axial[:,1]/2,axial[:,1]*math.sqrt(3)/2));mappings=[]
        for reflected in (False,True):
            points=expected.copy()
            if reflected:points[:,1]*=-1
            for rotation in range(6):
                theta=angle+rotation*math.pi/3;c,s=math.cos(theta),math.sin(theta);matrix=np.array([[c,-s],[s,c]])
                transformed=points@matrix.T;difference=np.linalg.norm(actual[:,None]-transformed[None,:],axis=-1);mapping=difference.argmin(axis=1)
                if len(set(mapping))!=37 or difference.min(axis=1).max()>1e-5:continue
                if all(self.codes[int(ctx.containerState(0).what(i,self.site))]==native.pieces.get(int(mapping[i]),'') for i in range(37)):mappings.append(tuple(map(int,mapping)))
        if not mappings:raise AssertionError('No Mini Hexchess geometry/setup isomorphism')
        self.mapping=mappings[0]
    def start(self):
        ctx=self.Context(self.game,self.Trial(self.game));self.game.start(ctx);return ctx
    def pieces(self,ctx):return {self.mapping[i]:self.codes[int(ctx.containerState(0).what(i,self.site))] for i in range(37) if int(ctx.containerState(0).what(i,self.site))}
    def turns(self,context):
        result={};actor=int(context.state().mover());before=self.pieces(context)
        def actions(move):
            for action in move.actions():
                if str(action.getClass().getSimpleName())=='Move':yield from actions(action)
                else:yield action
        def visit(ctx,endpoints=None,depth=0):
            if depth>3:raise AssertionError('Unbounded promotion subturn')
            if endpoints is not None and (ctx.trial().over() or int(ctx.state().mover())!=actor):
                a,b=endpoints;after=self.pieces(ctx);promotion=before[a].upper()=='P' and after[b].upper()!='P'
                name=NAMES[a]+NAMES[b]+(after[b].lower() if promotion else '');result[name]=ctx;return
            for move in self.game.moves(ctx).moves():
                pair=endpoints
                for action in actions(move):
                    if str(action.getClass().getSimpleName()).startswith('ActionMove'):
                        a,b=int(action.from_()),int(action.to())
                        if 0<=a<37 and 0<=b<37 and a!=b:pair=(self.mapping[a],self.mapping[b])
                if pair is None:raise AssertionError('Unexpected non-movement action before promotion')
                child=self.Context(ctx);self.game.apply(child,move);visit(child,pair,depth+1)
        visit(context);return result
    def compare(self,games=4,plies=120,seed=1729):
        if type(games)is not int or type(plies)is not int or min(games,plies)<1:raise ValueError('Positive budgets required')
        rng=random.Random(seed);positions=promotions=ended=protocol_draws=0
        for _ in range(games):
            board=Board();ctx=self.start()
            for _ in range(plies+1):
                if self.pieces(ctx)!=board.pieces:raise AssertionError('Mini Hexchess piece mismatch')
                positions+=1;outcome=board.outcome();terminal=bool(ctx.trial().over())
                if outcome is not None:
                    if not terminal and outcome.winner is None:protocol_draws+=1;break
                    if not terminal:raise AssertionError('Natural terminal mismatch')
                    ranks=list(ctx.trial().ranking());winner=None if ranks[1]==ranks[2] else ranks[1]<ranks[2]
                    if winner!=outcome.winner:raise AssertionError('Natural winner mismatch')
                    ended+=1;break
                if terminal:raise AssertionError('Unexpected Ludii terminal/protocol')
                turns=self.turns(ctx)
                if set(turns)!=set(board.legal_moves):raise AssertionError('Mini Hexchess legal mismatch: '+str((set(turns)-set(board.legal_moves),set(board.legal_moves)-set(turns))))
                if len(board.moves)>=plies:break
                move=rng.choice(sorted(turns));promotions+=len(move)==5;ctx=turns[move];board.push(move)
        return dict(games=games,positions=positions,promotions=promotions,natural_terminal_games=ended,native_counter_draws=protocol_draws,
            scope='independent movement and atomic promotion; draw/counter protocols identified separately',seed=seed,jar_sha256=hashlib.sha256(self.jar.read_bytes()).hexdigest())
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--games',type=int,default=4);parser.add_argument('--plies',type=int,default=120);parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=LudiiOracle().compare(args.games,args.plies)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
