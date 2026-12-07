"""Optional bounded USI teacher; importing this module never starts an engine."""
from pathlib import Path
import argparse,json,math,queue,re,subprocess,threading,time
from .rules import restore

class USIEngine:
    def __init__(self,command,nodes=5000,timeout=30):
        if type(nodes)is not int or nodes<1 or timeout<=0:raise ValueError('Positive node/time budget required')
        self.nodes,self.timeout=nodes,timeout;self.lines=queue.Queue()
        self.process=subprocess.Popen([str(command)] if isinstance(command,(str,Path)) else command,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8',errors='replace',
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        def read():
            for line in self.process.stdout:self.lines.put(line.rstrip())
            self.lines.put(None)
        threading.Thread(target=read,daemon=True).start()
        try:self.send('usi');self.until('usiok');self.send('isready');self.until('readyok')
        except Exception:self.close();raise
    def send(self,text):self.process.stdin.write(text+'\n');self.process.stdin.flush()
    def until(self,prefix):
        deadline=time.monotonic()+self.timeout;lines=[]
        while True:
            try:line=self.lines.get(timeout=max(.001,deadline-time.monotonic()))
            except queue.Empty:raise TimeoutError('USI response timed out') from None
            if line is None:raise RuntimeError('USI engine closed unexpectedly')
            lines.append(line)
            if line.startswith(prefix):return lines
            if time.monotonic()>=deadline:raise TimeoutError('USI response timed out')
    def label(self,board):
        if board.outcome()is not None:raise ValueError('A nonterminal position is required')
        # Current SFEN is sufficient for one search, but preserve the physical
        # root/history so repetition-aware engines see the actual trajectory.
        observation=board.snapshot();root=observation.get('sfen',observation.get('root_sfen'))
        if root is None:root=observation.get('root',{}).get('sfen')
        if root is None:raise ValueError('Snapshot lacks root SFEN')
        moves=observation.get('moves',[])
        if any(m.startswith('declare_') for m in moves):raise ValueError('Cannot search after a declaration')
        self.send('position sfen '+root+(' moves '+' '.join(moves) if moves else ''));self.send('go nodes '+str(self.nodes))
        lines=self.until('bestmove');target=next(line.split()[1] for line in reversed(lines) if line.startswith('bestmove '))
        target={'win':'declare_win'}.get(target,target)
        if target not in board.legal_moves:raise ValueError('USI engine returned an illegal/non-project action: '+target)
        score=next((int(m[1]) for line in reversed(lines) if (m:=re.search(r'\bscore cp (-?\d+)',line))),None)
        return dict(target=target,value=None if score is None else math.tanh(score/600),teacher='external_usi',
            teacher_cp=score,teacher_nodes_budget=self.nodes,value_mapping='tanh(cp/600), heuristic target, not calibrated win probability')
    def close(self):
        if self.process.poll()is None:
            try:self.send('quit');self.process.wait(timeout=min(self.timeout,3))
            except (BrokenPipeError,OSError,subprocess.TimeoutExpired):self.process.kill();self.process.wait()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--engine',required=True);parser.add_argument('--positions',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--nodes',type=int,default=5000)
    args=parser.parse_args();from .supervised import read_rows
    rows=read_rows(args.positions)
    with USIEngine(args.engine,args.nodes) as engine:labelled=[dict(row,**engine.label(restore(row['observation']))) for row in rows]
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(labelled,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
