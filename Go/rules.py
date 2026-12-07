"""Tromp–Taylor Go with komi, positional superko and literal play-out scoring.

Black=True, White=False; points row*size+column, row 0 is the bottom edge.
Pass is exempt from superko. Own zero-liberty strings are removed AFTER enemy
captures; no Japanese/Chinese tournament dead-stone agreement is inferred.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import math
import re

REPRESENTATION_VERSION = 'go-tromp-taylor-psk-v1'
RULESET = 'tromp-taylor'
PASS = 'pass'
COLUMNS = 'ABCDEFGHJKLMNOPQRST'


@lru_cache(maxsize=18)
def adjacency(size):
    return tuple(tuple(nr*size+nc for nr,nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                       if 0 <= nr < size and 0 <= nc < size)
                 for r in range(size) for c in range(size))


def point_name(point,size):
    if type(point) is not int or not 0 <= point < size*size:
        raise ValueError('Point out of range')
    row,col=divmod(point,size)
    return COLUMNS[col]+str(row+1)


def parse_point(move,size):
    if not isinstance(move,str) or not re.fullmatch(r'[A-HJ-T](?:[1-9]|1[0-9])',move):
        raise ValueError(f'Invalid Go coordinate: {move}')
    col=COLUMNS.index(move[0]); row=int(move[1:])-1
    if row >= size or col >= size: raise ValueError('Point outside board')
    return row*size+col


def string_at(points,point,neighbors):
    color=points[point]
    if not color: raise ValueError('An empty point is not a stone string')
    stones,liberties={point},set()
    todo=[point]
    while todo:
        for other in neighbors[todo.pop()]:
            if not points[other]: liberties.add(other)
            elif points[other]==color and other not in stones:
                stones.add(other); todo.append(other)
    return frozenset(stones),frozenset(liberties)


@dataclass(frozen=True)
class Outcome:
    winner: bool | None
    black_score: float
    white_score: float
    termination: str = 'two_passes_area'

    def result(self):
        return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'


class Board:
    def __init__(self,size=19,komi=7.5,setup=(),turn=True,moves=()):
        if type(size) is not int or not 2 <= size <= 19:
            raise ValueError('Board size must be an integer in [2,19]')
        if isinstance(komi,bool) or not isinstance(komi,(int,float)) or not math.isfinite(komi):
            raise ValueError('Komi must be finite')
        if type(turn) is not bool: raise ValueError('Turn must be a bool (black=True)')
        points=[0]*(size*size)
        canonical=[]
        for item in setup:
            if len(item)!=2: raise ValueError('Setup requires [point, color] pairs')
            point,color=item
            if type(point) is not int or not 0 <= point < size*size or type(color) is not int or color not in (-1,1):
                raise ValueError('Invalid setup stone')
            if points[point]: raise ValueError('Duplicate setup point')
            points[point]=color; canonical.append((point,color))
        self.size,self.komi,self.turn=size,float(komi),turn
        self.points=tuple(points)
        for stones,liberties in self.groups:
            if not liberties: raise ValueError('Setup has a string without liberties')
        self.root=dict(size=size,komi=float(komi),setup=sorted(canonical),turn=turn)
        self.moves=()
        self.seen=frozenset((self.points,))
        self.consecutive_passes=0
        self.last_capture=()
        self.last_self_capture=()
        for move in moves: self.push(move)

    @property
    def neighbors(self): return adjacency(self.size)

    @cached_property
    def groups(self):
        result=[]; visited=set()
        for node,color in enumerate(self.points):
            if color and node not in visited:
                group=string_at(self.points,node,self.neighbors)
                result.append(group); visited.update(group[0])
        return tuple(result)

    @cached_property
    def group_map(self):
        return {stone:(stones,libs) for stones,libs in self.groups for stone in stones}

    def trial(self,point):
        """Return resulting placement/captures before testing superko."""
        if self.points[point]: raise ValueError('Occupied point')
        color=1 if self.turn else -1
        points=list(self.points); points[point]=color
        captured=set()
        for other in self.neighbors[point]:
            if points[other]==-color:
                stones,libs=string_at(points,other,self.neighbors)
                if not libs:
                    captured.update(stones)
                    for stone in stones: points[stone]=0
        stones,libs=string_at(points,point,self.neighbors)
        self_removed=set()
        if not libs:
            self_removed.update(stones)
            for stone in stones: points[stone]=0
        return tuple(points),tuple(sorted(captured)),tuple(sorted(self_removed))

    @cached_property
    def legal_plays(self):
        if self.outcome() is not None: return {}
        result={}
        for point,color in enumerate(self.points):
            if not color:
                trial=self.trial(point)
                if trial[0] not in self.seen:
                    result[point_name(point,self.size)]=trial
        return result

    @property
    def legal_moves(self):
        return [] if self.outcome() is not None else [*self.legal_plays,PASS]

    def copy(self):
        board=object.__new__(Board)
        board.__dict__=self.__dict__.copy()
        return board

    def push(self,move):
        if self.outcome() is not None: raise ValueError('Game has ended')
        if move==PASS:
            self.consecutive_passes+=1
            self.last_capture=self.last_self_capture=()
        else:
            point=parse_point(move,self.size)
            if self.points[point]: raise ValueError('Occupied point')
            trial=self.__dict__.get('legal_plays',{}).get(move)
            if trial is None: trial=self.trial(point)
            if trial[0] in self.seen: raise ValueError('Positional superko violation')
            self.points,self.last_capture,self.last_self_capture=trial
            self.seen=self.seen | {self.points}
            self.consecutive_passes=0
        self.turn=not self.turn
        self.moves=(*self.moves,move)
        for key in ('groups','group_map','legal_plays','_outcome','area'):
            self.__dict__.pop(key,None)

    def successor(self,move):
        board=self.copy(); board.push(move); return board

    @cached_property
    def area(self):
        black=sum(p==1 for p in self.points)
        white=sum(p==-1 for p in self.points)
        visited=set()
        for point,color in enumerate(self.points):
            if color or point in visited: continue
            region={point}; boundary=set(); todo=[point]; visited.add(point)
            while todo:
                for other in self.neighbors[todo.pop()]:
                    if self.points[other]: boundary.add(self.points[other])
                    elif other not in visited:
                        visited.add(other); region.add(other); todo.append(other)
            if boundary=={1}: black+=len(region)
            elif boundary=={-1}: white+=len(region)
        return float(black),float(white)+self.komi

    @cached_property
    def _outcome(self):
        if self.consecutive_passes < 2: return None
        black,white=self.area
        return Outcome(None if black==white else black>white,black,white)

    def outcome(self): return self._outcome

    def snapshot(self):
        return dict(root=dict(self.root,setup=[list(pair) for pair in self.root['setup']]),
                    moves=list(self.moves),representation=REPRESENTATION_VERSION)

    def position_key(self):
        # Conservative duplicate grouping: same board+turn must share a split,
        # even when their superko histories differ.
        return (self.size,self.komi,self.points,self.turn)


def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:
        raise ValueError('Incompatible Go representation or rules')
    return Board(**observation['root'],moves=observation['moves'])
