"""Standard Xiangqi using the pinned pyffish AXF adjudication and full history."""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re
import pyffish as sf
VARIANT='xiangqi'
REPRESENTATION_VERSION='xiangqi-movement-v1-pyffish-0.0.90'
STARTING_FEN=sf.start_fen(VARIANT)
PIECES='PNBRACK'

def square(name):
    if not isinstance(name,str) or not re.fullmatch(r'[a-i](?:[1-9]|10)',name):
        raise ValueError('Invalid Xiangqi square')
    return (int(name[1:])-1)*9+ord(name[0])-97
def square_name(index):
    if type(index)is not int or not 0<=index<90:raise ValueError('Square out of range')
    return chr(97+index%9)+str(index//9+1)
def endpoints(move):
    match=re.fullmatch(r'([a-i](?:[1-9]|10))([a-i](?:[1-9]|10))',move)
    if not match:raise ValueError('Invalid Xiangqi move')
    return square(match[1]),square(match[2])
def placement(text):
    rows=text.split('/')
    if len(rows)!=10:raise ValueError('Ten ranks required')
    pieces={}
    for row,text in enumerate(reversed(rows)):
        col=0
        for token in text:
            if token in '123456789':col+=int(token)
            elif token.upper() in PIECES:
                if col>=9:raise ValueError('Invalid rank width')
                pieces[row*9+col]=token;col+=1
            else:raise ValueError('Invalid piece')
        if col!=9:raise ValueError('Invalid rank width')
    return pieces
@dataclass(frozen=True)
class Outcome:
    winner: bool | None
    termination: str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,fen=STARTING_FEN,moves=()):
        fields=fen.split()
        if len(fields)!=6 or fields[1] not in ('w','b'):raise ValueError('Invalid Xiangqi FEN')
        pieces=placement(fields[0])
        if list(pieces.values()).count('K')!=1 or list(pieces.values()).count('k')!=1:
            raise ValueError('Both generals required')
        self.root_fen=fen;self.moves=[]
        for move in moves:self.push(move)
    @cached_property
    def fen(self):return _fen(self.root_fen,tuple(self.moves))
    @property
    def root(self):return self.root_fen
    @property
    def turn(self):return self.fen.split()[1]=='w'
    @property
    def player(self):return 1 if self.turn else 2
    @cached_property
    def pieces(self):return placement(self.fen.split()[0])
    @property
    def halfmove_clock(self):return int(self.fen.split()[4])
    def is_check(self):return _check(self.root_fen,tuple(self.moves))
    @cached_property
    def engine_moves(self):return tuple(sorted(_legal(self.root_fen,tuple(self.moves))))
    @cached_property
    def _outcome(self):
        if not self.engine_moves:return Outcome(not self.turn,'checkmate' if self.is_check() else 'stalemate_loss')
        immediate,score=_immediate(self.root_fen,tuple(self.moves))
        optional,value=_optional(self.root_fen,tuple(self.moves))
        if immediate or optional:
            score=score if immediate else value
            return Outcome(None if score==0 else self.turn if score>0 else not self.turn,
                           'repetition_or_no_capture_draw' if score==0 else 'axf_perpetual_check_or_chase_loss')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() is not None else self.engine_moves
    def push(self,move):
        endpoints(move)
        if move not in self.legal_moves:raise ValueError('Illegal Xiangqi move: '+move)
        self.moves=[*self.moves,move]
        for name in ('fen','pieces','engine_moves','_outcome'):self.__dict__.pop(name,None)
    def copy(self):
        result=object.__new__(Board);result.__dict__=dict(self.__dict__);result.moves=list(self.moves);return result
    def successor(self,move):
        result=self.copy();result.push(move);return result
    def position_key(self):return ' '.join(self.fen.split()[:2])
    def position_counts(self):
        return Counter(' '.join(_fen(self.root_fen,tuple(self.moves[:i])).split()[:2])
                       for i in range(len(self.moves)+1))
    def snapshot(self):return dict(fen=self.root_fen,moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Xiangqi representation')
    return Board(observation['fen'],observation['moves'])


def parse_placement(fen):
    """Map a placement field or full FEN to canonical bottom-up site IDs."""
    return placement(fen.split()[0])

# Engine queries are pure for the complete (root, history); caching never drops
# repetition/chase history or changes AXF adjudication.
from functools import lru_cache
@lru_cache(maxsize=4096)
def _fen(root,moves):return sf.get_fen(VARIANT,root,list(moves))
@lru_cache(maxsize=4096)
def _check(root,moves):return sf.gives_check(VARIANT,root,list(moves))
@lru_cache(maxsize=4096)
def _legal(root,moves):return tuple(sf.legal_moves(VARIANT,root,list(moves)))
@lru_cache(maxsize=4096)
def _immediate(root,moves):return tuple(sf.is_immediate_game_end(VARIANT,root,list(moves)))
@lru_cache(maxsize=4096)
def _optional(root,moves):return tuple(sf.is_optional_game_end(VARIANT,root,list(moves)))
