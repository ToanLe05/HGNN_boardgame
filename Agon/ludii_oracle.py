"""Bounded differential comparison with the official Agon rules in Ludii."""
from pathlib import Path
import argparse,hashlib,json,random
from .rules import Board,move_name
ROOT=Path(__file__).resolve().parents[1]
class LudiiOracle:
    def __init__(self,jar=None,jvm=None,work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        self.jar=Path(jar or ROOT/'LudiiPythonAI/Ludii.jar').resolve();ensure_jvm(self.jar,work,jvm)
        self.game=jpype.JClass('other.GameLoader').loadGameFromName('/lud/board/race/fill/Agon.lud')
        self.Context=jpype.JClass('other.context.Context');self.Trial=jpype.JClass('other.trial.Trial');self.site=self.game.board().defaultSite()
    def compare(self,games=4,plies=300,seed=1729):
        if type(games)is not int or type(plies)is not int or min(games,plies)<1:raise ValueError('Positive budgets required')
        rng=random.Random(seed);positions=captured=terminal=0
        for _ in range(games):
            b=Board();ctx=self.Context(self.game,self.Trial(self.game));self.game.start(ctx)
            for _ in range(plies+1):
                container=ctx.containerState(0)
                if tuple(int(container.what(i,self.site)) for i in range(91))!=b.points:raise AssertionError('Agon occupancy mismatch')
                flags=frozenset(i for i in range(91) if int(container.state(i,self.site)))
                if flags!=b.captured:raise AssertionError('Agon captured flags mismatch')
                outcome=b.outcome();ended=bool(ctx.trial().over());positions+=1;captured+=bool(flags)
                if ended!=(outcome is not None):raise AssertionError('Agon terminal mismatch')
                if ended:
                    ranks=list(ctx.trial().ranking());winner=None if ranks[1]==ranks[2] else ranks[1]<ranks[2]
                    if winner!=outcome.winner:raise AssertionError('Agon winner mismatch')
                    terminal+=1;break
                moves={move_name(int(m.from_()),int(m.to())):m for m in self.game.moves(ctx).moves()}
                if set(moves)!=set(b.legal_moves) or int(ctx.state().mover())!=b.player:raise AssertionError('Agon legal/mover mismatch')
                if len(b.moves)>=plies:break
                name=rng.choice(sorted(moves));self.game.apply(ctx,moves[name]);b.push(name)
        return dict(games=games,positions=positions,captured_positions=captured,terminal_games=terminal,
            operational_truncations=games-terminal,seed=seed,jar_sha256=hashlib.sha256(self.jar.read_bytes()).hexdigest())
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--games',type=int,default=4);parser.add_argument('--plies',type=int,default=300);parser.add_argument('--seed',type=int,default=1729);parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=LudiiOracle().compare(args.games,args.plies,args.seed)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
