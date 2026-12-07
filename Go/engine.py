"""Optional GTP teacher. Policy-only labels preserve setup and full history."""
import subprocess
class GTPTeacher:
    def __init__(self,command):
        self.process=subprocess.Popen([command] if isinstance(command,str) else command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8')
    def command(self,text):
        self.process.stdin.write(text+'\n');self.process.stdin.flush();lines=[]
        while True:
            line=self.process.stdout.readline()
            if not line:raise RuntimeError('GTP engine closed its output')
            if line=='\n':break
            lines.append(line.rstrip())
        result='\n'.join(lines)
        if result.startswith('?'):raise ValueError('GTP engine rejected command: '+result)
        return result.lstrip('= ').strip()
    def label(self,board):
        from .rules import Board,point_name
        self.command('boardsize '+str(board.size));self.command('clear_board');self.command('komi '+str(board.komi));self.command('kgs-rules tromp-taylor')
        for point,color in board.root['setup']:self.command('play '+('B' if color==1 else 'W')+' '+point_name(point,board.size))
        color=board.root['turn']
        for move in board.moves:self.command('play '+('B' if color else 'W')+' '+move);color=not color
        response=self.command('genmove '+('B' if board.turn else 'W')).strip()
        move='pass' if response.lower()=='pass' else response.upper()
        if move not in board.legal_moves:raise ValueError('GTP response is not a legal policy target')
        return dict(target=move,value=None,teacher='external_gtp_policy',teacher_score_is_value=False)
    def close(self):
        if self.process.poll() is None:
            try:self.command('quit')
            finally:self.process.terminate();self.process.wait(timeout=10)
from .rules import restore
class SearchTeacher:
    """Bounded local policy fallback; emits a value only for an immediate outcome."""
    def __init__(self,depth=1,max_nodes=10000):
        if depth<1 or max_nodes<1:raise ValueError('Positive search budget required')
        self.depth,self.max_nodes=depth,max_nodes
    def label(self,board):
        if board.outcome() is not None:raise ValueError('Terminal position')
        if len(board.legal_moves)>self.max_nodes:raise RuntimeError('Teacher search budget exhausted')
        color=1 if board.turn else -1;choices=[]
        for move in board.legal_moves:
            after=board.successor(move);out=after.outcome();value=None if out is None else 0 if out.winner is None else 1 if out.winner==board.turn else -1
            score=(sum(p==color for p in after.points)-sum(p==-color for p in after.points)) if value is None else 10000*value
            choices.append((score,move,value))
        score,move,value=max(choices,key=lambda x:(x[0],x[1]))
        return dict(target=move,value=value,teacher='bounded_one_ply_go',teacher_depth=1,teacher_nodes=len(choices),teacher_score=score,teacher_score_is_value=False)
