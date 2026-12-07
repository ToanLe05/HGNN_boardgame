"""37-cell Mini Hexchess via pinned pyffish and attributed Betza configuration."""
from pathlib import Path
from dataclasses import dataclass
from functools import cached_property
import re
import pyffish as sf
VARIANT='minihexchess'
REPRESENTATION_VERSION='mini-hexchess-pyffish0090-100halfmove-no-repetition-v1'
sf.load_variant_config(Path(__file__).with_name('variants.ini').read_text(encoding='utf-8'))
START=sf.start_fen(VARIANT)
NAMES=tuple(chr(97+c)+str(r+1) for r in range(7) for c in range(7) if abs(c-r)<=3)
INDEX={name:i for i,name in enumerate(NAMES)}
def endpoints(move):
    if not isinstance(move,str) or not re.fullmatch(r'[a-g][1-7][a-g][1-7][rbn]?',move) or move[:2] not in INDEX or move[2:4] not in INDEX:raise ValueError('Invalid Mini Hexchess move')
    return INDEX[move[:2]],INDEX[move[2:4]]
def pieces_from_fen(fen):
    rows=fen.split()[0].split('/')
    if len(rows)!=7:raise ValueError('Seven FEN ranks required')
    result={}
    for r,text in enumerate(reversed(rows)):
        c=0
        for token in text:
            if token.isdigit():c+=int(token)
            elif token.upper() in 'PNBRK':
                name=chr(97+c)+str(r+1)
                if name not in INDEX:raise ValueError('Piece outside 37-cell board')
                result[INDEX[name]]=token;c+=1
            else:raise ValueError('Invalid Mini Hexchess piece')
        if c!=7:raise ValueError('Invalid rank width')
    return result
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,fen=START,moves=()):
        fields=fen.split()
        if len(fields)!=6 or fields[1] not in ('w','b'):raise ValueError('Invalid Mini Hexchess FEN')
        p=pieces_from_fen(fen)
        if list(p.values()).count('K')!=1 or list(p.values()).count('k')!=1:raise ValueError('Both kings required')
        self.root=dict(fen=fen);self.moves=();self._current_fen=_normal(fen)
        for move in moves:self.push(move)
    @cached_property
    def fen(self):return self._current_fen
    @cached_property
    def pieces(self):return pieces_from_fen(self.fen)
    @property
    def turn(self):return self.fen.split()[1]=='w'
    @property
    def player(self):return 1 if self.turn else 2
    @property
    def halfmove_clock(self):return int(self.fen.split()[4])
    def is_check(self):return _check(self.fen)
    @cached_property
    def engine_moves(self):return tuple(sorted(_legal(self.fen)))
    @cached_property
    def _outcome(self):
        if not self.engine_moves:return Outcome(not self.turn,'checkmate') if self.is_check() else Outcome(None,'stalemate')
        if self.halfmove_clock>=100:return Outcome(None,'one_hundred_quiet_halfmoves')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() else self.engine_moves
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        endpoints(move)
        if move not in self.legal_moves:raise ValueError('Illegal Mini Hexchess move')
        self._current_fen=_after(self.fen,move)
        self.moves=(*self.moves,move)
        for key in ('fen','pieces','engine_moves','_outcome'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return ' '.join(self.fen.split()[:2])
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Mini Hexchess representation')
    return Board(**obs['root'],moves=obs['moves'])

# Pure FEN queries; this variant disables repetition and retains its quiet counter.
from functools import lru_cache
@lru_cache(maxsize=8192)
def _normal(fen):return sf.get_fen(VARIANT,fen,[])
@lru_cache(maxsize=8192)
def _legal(fen):return tuple(sf.legal_moves(VARIANT,fen,[]))
@lru_cache(maxsize=8192)
def _check(fen):return sf.gives_check(VARIANT,fen,[])
@lru_cache(maxsize=8192)
def _after(fen,move):return sf.get_fen(VARIANT,fen,[move])
