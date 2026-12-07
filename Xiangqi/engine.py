"""Bounded deterministic negamax teacher; no fabricated numeric value labels.

Terminal-only ±1000 establishes a depth-limited forced result. Nonterminal
heuristic evaluations may choose policy labels but leave value=None.
"""
import argparse
import json
from pathlib import Path
from .rules import restore


def heuristic(board):
    return 0.  # Neutral nonterminal tie-break; no fabricated value label.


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
    args=parser.parse_args()
    teacher=SearchTeacher(args.depth,args.max_nodes)
    rows=[dict(row,**teacher.label(restore(row['observation']))) for row in read_rows(args.positions)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__': main()

class UCIEngine:
    """Explicit UCI process with rank-convention conversion and bounded labels."""
    def __init__(self,command,zero_based_ranks=False,nodes=5000,timeout=15):
        import subprocess,queue,threading
        self.zero_based_ranks=zero_based_ranks;self.nodes=nodes;self.timeout=timeout
        self.process=subprocess.Popen([command] if isinstance(command,str) else command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8')
        self.lines=queue.Queue()
        def reader():
            for line in self.process.stdout:self.lines.put(line.rstrip())
            self.lines.put(None)
        threading.Thread(target=reader,daemon=True).start();self.send('uci');self.until('uciok');self.send('setoption name UCI_Variant value xiangqi')
    def send(self,text):self.process.stdin.write(text+'\n');self.process.stdin.flush()
    def until(self,prefix):
        import time
        deadline=time.monotonic()+self.timeout;lines=[]
        while True:
            line=self.lines.get(timeout=max(.001,deadline-time.monotonic()))
            if line is None:raise RuntimeError('UCI engine closed')
            lines.append(line)
            if line.startswith(prefix):return lines
            if time.monotonic()>deadline:raise TimeoutError('UCI response timed out')
    def label(self,board):
        import re,math
        self.send('isready');self.until('readyok');self.send('position fen '+board.fen);self.send('go nodes '+str(getattr(self,'nodes',5000)))
        lines=self.until('bestmove');move=next(l.split()[1] for l in reversed(lines) if l.startswith('bestmove'))
        if self.zero_based_ranks:move=re.sub(r'([a-i])(\d+)',lambda m:m[1]+str(int(m[2])+1),move)
        score=next((int(m[1]) for line in reversed(lines) if (m:=re.search(r'score cp (-?\d+)',line))),None)
        return dict(target=move,value=math.tanh(score/600) if score is not None else None,teacher='external_uci',teacher_cp=score)
    def close(self):
        if self.process.poll() is None:self.send('quit');self.process.wait(timeout=self.timeout)
