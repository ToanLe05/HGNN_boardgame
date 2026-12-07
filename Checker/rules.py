"""English draughts: mandatory complete captures, crown ends a man's turn.

Explicit project protocol: automatic threefold repetition / 80 quiet king plies.
"""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from .topology import PLAYABLE,square,square_name
REPRESENTATION_VERSION='english-draughts-full-turn-auto3-80-v1'
MAX_PATH_LENGTH=13
def owner(piece):return 0 if not piece else 1 if piece in (1,3) else 2
def move_path(move):
    try:path=tuple(square(p) for p in move.split(':'))
    except (AttributeError,TypeError):raise ValueError('Invalid full path') from None
    if not 2<=len(path)<=MAX_PATH_LENGTH or any(p not in PLAYABLE for p in path):raise ValueError('Invalid full path')
    for a,b in zip(path,path[1:]):
        dr=abs(a//8-b//8);dc=abs(a%8-b%8)
        if dr!=dc or dr not in (1,2):raise ValueError('Invalid path segment')
    return path
def move_name(path):
    result=':'.join(square_name(p) for p in path);move_path(result);return result
@dataclass(frozen=True)
class MoveInfo:
    path:tuple
    captured:tuple=()
    promotion:bool=False
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=None,turn=True,quiet_clock=0,moves=()):
        if points is None:points=[1 if i in PLAYABLE and i//8<3 else 2 if i in PLAYABLE and i//8>4 else 0 for i in range(64)]
        if (len(points)!=64 or type(turn)is not bool or type(quiet_clock)is not int or quiet_clock<0 or
            any(type(p)is not int or p not in range(5) or (p and i not in PLAYABLE) or
                (p==1 and i//8==7) or (p==2 and i//8==0) for i,p in enumerate(points))):raise ValueError('Invalid draughts position')
        self.points=tuple(points);self.turn=turn;self.quiet_clock=quiet_clock;self.moves=()
        self.root=dict(points=list(points),turn=turn,quiet_clock=quiet_clock);self.counts=Counter([self.position_key()])
        for m in moves:self.push(m)
    @property
    def player(self):return 1 if self.turn else 2
    def position_key(self):return self.points,self.turn
    @cached_property
    def move_data(self):
        captures={};steps={}
        def directions(piece):return ((1,-1),(1,1),(-1,-1),(-1,1)) if piece>=3 else ((1,-1),(1,1)) if owner(piece)==1 else ((-1,-1),(-1,1))
        def jumps(cells,path,taken,piece):
            current=path[-1];found=False
            for dr,dc in directions(piece):
                r,c=current//8,current%8;mr,mc=r+dr,c+dc;tr,tc=r+2*dr,c+2*dc
                if not (0<=tr<8 and 0<=tc<8):continue
                mid,target=mr*8+mc,tr*8+tc
                if owner(cells[mid])!=3-self.player or cells[target]:continue
                found=True;child=list(cells);child[current]=child[mid]=0;child[target]=piece
                newpath=(*path,target);newtaken=(*taken,mid)
                promotion=piece<3 and tr==(7 if self.turn else 0)
                if promotion:captures[move_name(newpath)]=MoveInfo(newpath,newtaken,True)
                else:jumps(child,newpath,newtaken,piece)
            if not found and taken:captures[move_name(path)]=MoveInfo(path,taken,False)
        for source,piece in enumerate(self.points):
            if owner(piece)!=self.player:continue
            jumps(self.points,(source,),(),piece)
            for dr,dc in directions(piece):
                r,c=source//8+dr,source%8+dc
                if 0<=r<8 and 0<=c<8 and not self.points[r*8+c]:
                    path=(source,r*8+c);steps[move_name(path)]=MoveInfo(path,(),piece<3 and r==(7 if self.turn else 0))
        return dict(sorted((captures or steps).items()))
    @cached_property
    def _outcome(self):
        if not self.move_data:return Outcome(not self.turn,'no_moves_loss')
        if self.counts[self.position_key()]>=3:return Outcome(None,'threefold_repetition')
        if self.quiet_clock>=80:return Outcome(None,'eighty_quiet_king_turns')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() else tuple(self.move_data)
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);b.counts=self.counts.copy();return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal complete draughts move')
        info=self.move_data[move];cells=list(self.points);piece=cells[info.path[0]];cells[info.path[0]]=0
        for p in info.captured:cells[p]=0
        cells[info.path[-1]]=piece+2 if info.promotion else piece
        self.points=tuple(cells);self.quiet_clock=0 if piece<3 or info.captured else self.quiet_clock+1
        self.turn=not self.turn;self.moves=(*self.moves,move);self.counts[self.position_key()]+=1
        for key in ('move_data','_outcome'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible draughts representation')
    return Board(**observation['root'],moves=observation['moves'])
