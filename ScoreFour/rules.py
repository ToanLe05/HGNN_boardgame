"""4x4x4 gravity placement; natural four-in-line or full-board draw only."""
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import WINNING_LINES
REPRESENTATION_VERSION='score-four-4x4x4-gravity-first-line-v1'
def move_column(move):
    if not isinstance(move,str) or not re.fullmatch('[a-d][1-4]',move):raise ValueError('Invalid column')
    return (int(move[1])-1)*4+ord(move[0])-97
def move_name(column):
    if type(column)is not int or not 0<=column<16:raise ValueError('Invalid column')
    return chr(97+column%4)+str(column//4+1)
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=None,turn=True,moves=()):
        points=[0]*64 if points is None else list(points)
        if len(points)!=64 or type(turn)is not bool or any(type(p)is not int or p not in (0,1,2) for p in points):raise ValueError('Invalid Score Four board')
        for col in range(16):
            for z in range(1,4):
                if points[col+16*z] and not points[col+16*(z-1)]:raise ValueError('Floating piece violates gravity')
        self.points=tuple(points);self.turn=turn;self.moves=();self.lines=WINNING_LINES;self.root=dict(points=points,turn=turn)
        for m in moves:self.push(m)
    @property
    def player(self):return 1 if self.turn else 2
    @cached_property
    def heights(self):return tuple(sum(bool(self.points[c+16*z]) for z in range(4)) for c in range(16))
    @cached_property
    def _outcome(self):
        for line in self.lines:
            p=self.points[line[0]]
            if p and all(self.points[i]==p for i in line):return Outcome(p==1,'four_in_line')
        return Outcome(None,'board_full') if all(self.points) else None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() else tuple(move_name(c) for c,h in enumerate(self.heights) if h<4)
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Score Four column')
        c=move_column(move);p=list(self.points);p[c+16*self.heights[c]]=self.player;self.points=tuple(p);self.turn=not self.turn;self.moves=(*self.moves,move)
        for key in ('heights','_outcome'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.points,self.turn
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Score Four rules')
    return Board(**obs['root'],moves=obs['moves'])
