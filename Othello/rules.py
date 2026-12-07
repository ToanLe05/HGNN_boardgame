"""Independent Othello rules, including forced passes and true draws."""
from dataclasses import dataclass
REPRESENTATION_VERSION='othello-standard-grid-pass-draw-v1'
DIRECTIONS=tuple((a,b) for a in (-1,0,1) for b in (-1,0,1) if a or b)
@dataclass(frozen=True)
class Outcome:
    winner: bool | None
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'

class Board:
    def __init__(self,size=6,points=None,turn=True,moves=()):
        if size<4 or size%2:raise ValueError('Even board size >=4 required')
        self.size=size;self.turn=bool(turn);self.moves=()
        if points is None:
            cells=[0]*(size*size);a=size//2-1;b=a+1
            cells[a*size+b]=cells[b*size+a]=1;cells[a*size+a]=cells[b*size+b]=-1
            points=cells
        if len(points)!=size*size or any(v not in (-1,0,1) for v in points):raise ValueError('Invalid pieces')
        self.points=tuple(points);self.root={'size':size,'points':list(points),'turn':self.turn}
        for move in moves:self.push(move)
    def flips(self,action,player):
        n=self.size
        if action<0 or action>=n*n or self.points[action]:return ()
        r,c=divmod(action,n);out=[]
        for dr,dc in DIRECTIONS:
            a,b=r+dr,c+dc;line=[]
            while 0<=a<n and 0<=b<n and self.points[a*n+b]==-player:
                line.append(a*n+b);a+=dr;b+=dc
            if line and 0<=a<n and 0<=b<n and self.points[a*n+b]==player:out.extend(line)
        return tuple(out)
    def placements(self,player):return [str(i) for i in range(self.size**2) if self.flips(i,player)]
    def outcome(self):
        if self.placements(1) or self.placements(-1):return None
        diff=sum(self.points);return Outcome(None if diff==0 else diff>0)
    @property
    def legal_moves(self):
        if self.outcome() is not None:return []
        return self.placements(1 if self.turn else -1) or ['pass']
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Othello move: '+str(move))
        if move!='pass':
            action=int(move);player=1 if self.turn else -1;cells=list(self.points)
            for p in (action,*self.flips(action,player)):cells[p]=player
            self.points=tuple(cells)
        self.turn=not self.turn;self.moves=(*self.moves,move)
    def copy(self):
        result=object.__new__(Board);result.__dict__=dict(self.__dict__);return result
    def snapshot(self):return {'root':self.root,'moves':list(self.moves),'representation':REPRESENTATION_VERSION}
