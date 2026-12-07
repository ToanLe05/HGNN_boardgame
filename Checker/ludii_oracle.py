"""Compare complete native capture turns with official Ludii English Draughts."""
from pathlib import Path
import argparse,hashlib,json,random
from .rules import Board,move_name
ROOT=Path(__file__).resolve().parents[1]
class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        self.jar=Path(jar or ROOT/'LudiiPythonAI/Ludii.jar').resolve();ensure_jvm(self.jar,work,jvm)
        self.game=jpype.JClass('other.GameLoader').loadGameFromName('/lud/board/war/leaping/diagonal/English Draughts.lud')
        self.Context=jpype.JClass('other.context.Context');self.Trial=jpype.JClass('other.trial.Trial');self.site=self.game.board().defaultSite()
    def complete_turns(self,context):
        result={};actor=int(context.state().mover())
        def actions(move):
            for action in move.actions():
                if str(action.getClass().getSimpleName())=='Move':yield from actions(action)
                else:yield action
        def visit(ctx,path):
            if path and (ctx.trial().over() or int(ctx.state().mover())!=actor):
                result[move_name(tuple(path))]=ctx;return
            if len(path)>13:raise AssertionError('Unbounded Ludii jump continuation')
            for move in self.game.moves(ctx).moves():
                steps=[]
                for action in actions(move):
                    if str(action.getClass().getSimpleName()).startswith('ActionMove'):
                        a,b=int(action.from_()),int(action.to())
                        if a!=b:steps.append((a,b))
                if not steps:raise AssertionError('Unexpected action '+str(move)+' after '+str(path)+' classes '+str([str(a.getClass().getSimpleName()) for a in move.actions()]))
                route=list(path)
                for a,b in steps:
                    if not route:route.append(a)
                    if route[-1]!=a:raise AssertionError('Noncontinuous Ludii capture path')
                    route.append(b)
                child=self.Context(ctx);self.game.apply(child,move);visit(child,route)
        visit(context,[]);return result
    def compare(self,games=4,plies=300,seed=1729):
        if type(games)is not int or type(plies)is not int or min(games,plies)<1:raise ValueError('Positive budgets required')
        rng=random.Random(seed);positions=terminal=draw_conventions=multijumps=0
        for _ in range(games):
            board=Board();ctx=self.Context(self.game,self.Trial(self.game));self.game.start(ctx)
            for _ in range(plies+1):
                actual=tuple(int(ctx.containerState(0).what(i,self.site)) for i in range(64))
                if actual!=board.points:raise AssertionError('Draughts piece/crown mismatch')
                positions+=1;outcome=board.outcome();ended=bool(ctx.trial().over())
                if outcome is not None:
                    if outcome.winner is None and not ended:draw_conventions+=1;break
                    if not ended:raise AssertionError('Draughts natural terminal mismatch')
                    ranks=list(ctx.trial().ranking());winner=None if ranks[1]==ranks[2] else ranks[1]<ranks[2]
                    if winner!=outcome.winner:raise AssertionError('Draughts winner mismatch')
                    terminal+=1;break
                if ended:raise AssertionError('Unexpected Ludii terminal result')
                turns=self.complete_turns(ctx)
                if set(turns)!=set(board.legal_moves) or int(ctx.state().mover())!=board.player:raise AssertionError('Draughts complete legal-turn mismatch')
                if len(board.moves)>=plies:break
                name=rng.choice(sorted(turns));multijumps+=name.count(':')>1;ctx=turns[name];board.push(name)
        return dict(games=games,positions=positions,terminal_games=terminal,multijumps=multijumps,
            native_protocol_draws=draw_conventions,scope='physical moves/crowns/natural wins; native automatic 3-fold/80 quiet-king plies identified separately',
            seed=seed,jar_sha256=hashlib.sha256(self.jar.read_bytes()).hexdigest())
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--games',type=int,default=4);parser.add_argument('--plies',type=int,default=300);parser.add_argument('--seed',type=int,default=1729);parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=LudiiOracle().compare(args.games,args.plies,args.seed)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
