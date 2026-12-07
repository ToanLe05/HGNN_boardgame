"""Shogi movement via fixed pyffish; JSA-2025 declaration/500-ply protocol.

Public: SFEN (b=Sente), USI 7g7f / 2b3c+ / P*5e. Native pyffish uses w=Sente,
a1..i9 and P@e5; SFEN must be converted, not passed unmodified to that API.
"""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re
import pyffish as sf

if sf.version()!=(0,0,90): raise RuntimeError('Install pyffish==0.0.90 for the declared rules version')
VARIANT='shogi'
REPRESENTATION_VERSION='shogi-pyffish-0.0.90-jsa2025-v1'
STARTING_SFEN='lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1'
BASE_TYPES=('P','L','N','S','G','B','R','K')
BOARD_TYPES=BASE_TYPES+('+P','+L','+N','+S','+B','+R')
HAND_TYPES=BASE_TYPES[:-1]
LIMITS=dict(P=18,L=4,N=4,S=4,G=4,B=2,R=2,K=2)
DECLARE_WIN='declare_win'
DECLARE_DRAW='declare_draw'
GLOBAL_ACTIONS=(DECLARE_WIN,DECLARE_DRAW)


def square(name):
    if not isinstance(name,str) or not re.fullmatch('[1-9][a-i]',name): raise ValueError('Invalid USI square')
    return (8-(ord(name[1])-97))*9+(9-int(name[0]))


def square_name(node):
    if type(node) is not int or not 0<=node<81: raise ValueError('Square out of range')
    row,col=divmod(node,9); return str(9-col)+chr(97+8-row)


def native_square(node):
    row,col=divmod(node,9); return chr(97+col)+str(row+1)


def parse_move(move):
    if move in GLOBAL_ACTIONS: return -1,-1,None,False
    if not isinstance(move,str): raise ValueError('USI action must be a string')
    match=re.fullmatch(r'([PLNSGBR])\*([1-9][a-i])',move)
    if match: return -1,square(match[2]),match[1],False
    match=re.fullmatch(r'([1-9][a-i])([1-9][a-i])(\+?)',move)
    if not match: raise ValueError('Invalid USI move/drop')
    source,target=square(match[1]),square(match[2])
    if source==target: raise ValueError('Source and target must differ')
    return source,target,None,bool(match[3])


def to_native(move):
    source,target,drop,promote=parse_move(move)
    if move in GLOBAL_ACTIONS: raise ValueError('Declaration is not a physical engine move')
    return drop+'@'+native_square(target) if drop else native_square(source)+native_square(target)+('+' if promote else '')


def from_native(move):
    match=re.fullmatch(r'([PLNSGBR])@([a-i])([1-9])',move)
    if match: return match[1]+'*'+square_name((int(match[3])-1)*9+ord(match[2])-97)
    match=re.fullmatch(r'([a-i])([1-9])([a-i])([1-9])(\+?)',move)
    if not match: raise ValueError('Unsupported native Shogi action')
    source=(int(match[2])-1)*9+ord(match[1])-97
    target=(int(match[4])-1)*9+ord(match[3])-97
    return square_name(source)+square_name(target)+match[5]


def parse_placement(placement):
    rows=placement.split('/')
    if len(rows)!=9: raise ValueError('Shogi requires nine ranks')
    pieces={}
    for top,text in enumerate(rows):
        col=0; promoted=False
        for char in text:
            if char=='+':
                if promoted: raise ValueError('Duplicate promotion prefix')
                promoted=True; continue
            if char in '123456789':
                if promoted: raise ValueError('Promotion prefix before empty run')
                col+=int(char); continue
            token=('+' if promoted else '')+char
            if token.upper() not in BOARD_TYPES or col>=9: raise ValueError('Invalid SFEN piece/rank')
            pieces[(8-top)*9+col]=token; col+=1; promoted=False
        if promoted or col!=9: raise ValueError('Invalid SFEN rank width')
    return pieces


def parse_hands(text):
    hands=[Counter(),Counter()]
    if text=='-': return hands
    offset=0
    for match in re.finditer(r'([1-9][0-9]*)?([PLNSGBRplnsgbr])',text):
        if match.start()!=offset: raise ValueError('Invalid SFEN hand')
        offset=match.end(); count=int(match[1] or 1); token=match[2]
        side=0 if token.isupper() else 1
        if token.upper() in hands[side]: raise ValueError('Duplicate hand entry')
        if count>LIMITS[token.upper()]: raise ValueError('Too many hand pieces')
        hands[side][token.upper()]=count
    if offset!=len(text) or not text: raise ValueError('Invalid SFEN hand')
    return hands


def format_hands(hands):
    text=''
    for side in (0,1):
        for kind in ('R','B','G','S','N','L','P'):
            count=hands[side][kind]
            if count: text+=(str(count) if count>1 else '')+(kind if side==0 else kind.lower())
    return text or '-'


def validate_sfen(sfen):
    if not isinstance(sfen,str): raise ValueError('SFEN must be text')
    fields=sfen.split()
    if len(fields)!=4 or fields[1] not in ('b','w') or not re.fullmatch('[1-9][0-9]*',fields[3]):
        raise ValueError('SFEN requires placement, b/w, hands and positive move number')
    pieces=parse_placement(fields[0]); hands=parse_hands(fields[2])
    if list(pieces.values()).count('K')!=1 or list(pieces.values()).count('k')!=1:
        raise ValueError('Require one king per side')
    total=Counter(p.lstrip('+').upper() for p in pieces.values())
    for hand in hands: total.update(hand)
    if any(total[k]>limit for k,limit in LIMITS.items()): raise ValueError('Shogi material exceeds physical set')
    files={True:set(),False:set()}
    for node,piece in pieces.items():
        row,col=divmod(node,9); upper=piece[-1].isupper(); token=piece.upper()
        last=8 if upper else 0
        if token in ('P','L') and row==last or token=='N' and (row>=7 if upper else row<=1):
            raise ValueError('Immobile unpromoted piece in SFEN')
        if token=='P':
            if col in files[upper]: raise ValueError('Nifu in root SFEN')
            files[upper].add(col)
    fields[2]=format_hands(hands)
    canonical=' '.join(fields)
    pocket=''.join((kind if side==0 else kind.lower())*hands[side][kind]
                   for side in (0,1) for kind in ('R','B','G','S','N','L','P'))
    native=f"{fields[0]}[{pocket}] {'w' if fields[1]=='b' else 'b'} - - 0 {max(1,(int(fields[3])+1)//2)}"
    if sf.validate_fen(native,VARIANT)!=sf.FEN_OK: raise ValueError('Native validator rejected SFEN')
    opponent=native.split(); opponent[1]='b' if opponent[1]=='w' else 'w'
    if sf.gives_check(VARIANT,' '.join(opponent),[]): raise ValueError('Previous mover left its king in check')
    return canonical,native


def legal_native_moves(root,history):
    history=list(history); legal=[]
    for move in sf.legal_moves(VARIANT,root,history):
        # The backend exposes pawn-drop mate as a move with a losing
        # game_result. JSA forbids making it, so remove it at this boundary.
        if move.startswith('P@'):
            child=history+[move]
            if sf.gives_check(VARIANT,root,child) and not sf.legal_moves(VARIANT,root,child):
                continue
        legal.append(move)
    return legal


@dataclass(frozen=True)
class Outcome:
    winner: bool | None
    termination: str
    def result(self): return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'


class Board:
    def __init__(self,sfen=STARTING_SFEN,moves=()):
        canonical,native=validate_sfen(sfen)
        self.root={'sfen':canonical}; self._native_root=native
        self.moves=(); self._native_moves=(); self._declaration_outcome=None
        # Once ply 500 ends in check, only a non-checking move by that
        # checking side ends the extension; the defender's evasion does not.
        self._extended_checker=(not self.turn) if int(canonical.split()[3])-1>=500 and self.is_check() else None
        for move in moves: self.push(move)

    @cached_property
    def sfen(self):
        fields=sf.get_fen(VARIANT,self._native_root,list(self._native_moves),False,True).split()
        fields[2]=format_hands(parse_hands(fields[2]))
        fields[3]=str(int(self.root['sfen'].split()[3])+len(self._native_moves))
        return ' '.join(fields)

    @cached_property
    def turn(self): return self.sfen.split()[1]=='b'
    @property
    def player(self): return 1 if self.turn else 2
    @cached_property
    def pieces(self): return parse_placement(self.sfen.split()[0])
    @cached_property
    def hands(self): return tuple(tuple(h[k] for k in HAND_TYPES) for h in parse_hands(self.sfen.split()[2]))
    @cached_property
    def engine_moves(self):
        return tuple(sorted(from_native(m) for m in legal_native_moves(self._native_root,self._native_moves)))
    @cached_property
    def _check(self): return sf.gives_check(VARIANT,self._native_root,list(self._native_moves))
    def is_check(self): return self._check

    @cached_property
    def declaration_status(self):
        owned=[(node,p) for node,p in self.pieces.items() if p[-1].isupper()==self.turn]
        def in_camp(node): return node//9>=6 if self.turn else node//9<=2
        king=next(node for node,p in owned if p.upper()=='K')
        camp=[p for node,p in owned if in_camp(node) and p.upper()!='K']
        points=sum(5 if p.lstrip('+').upper() in ('B','R') else 1 for p in camp)
        points+=sum(count*(5 if kind in ('B','R') else 1) for kind,count in zip(HAND_TYPES,self.hands[0 if self.turn else 1]))
        eligible=in_camp(king) and len(camp)>=10 and not self.is_check() and int(self.sfen.split()[3])-1<500
        return dict(eligible=eligible,points=points,camp_pieces=len(camp),
                    win=eligible and points>=31,draw=eligible and 24<=points<=30)

    @property
    def legal_moves(self):
        if self.outcome() is not None: return ()
        extra=(() if not self.declaration_status['win'] else (DECLARE_WIN,))+(() if not self.declaration_status['draw'] else (DECLARE_DRAW,))
        return self.engine_moves+extra

    @cached_property
    def _outcome(self):
        if self._declaration_outcome is not None: return self._declaration_outcome
        args=(VARIANT,self._native_root,list(self._native_moves))
        if not self.engine_moves:
            return Outcome(not self.turn,'checkmate' if self.is_check() else 'no_legal_moves_loss')
        optional,score=sf.is_optional_game_end(*args)
        if optional:
            return Outcome(None if score==0 else self.turn if score>0 else not self.turn,
                           'fourfold_repetition' if score==0 else 'perpetual_check_loss')
        if int(self.sfen.split()[3])-1>=500 and self._extended_checker is None:
            return Outcome(None,'jsa_500_ply_no_result')
        return None

    def outcome(self): return self._outcome
    def position_key(self): return ' '.join(self.sfen.split()[:3])

    def repetition_counts(self):
        counts=Counter()
        for i in range(len(self._native_moves)+1):
            position=sf.get_fen(VARIANT,self._native_root,list(self._native_moves[:i]),False,True)
            fields=position.split()[:3]; fields[2]=format_hands(parse_hands(fields[2]))
            counts[' '.join(fields)]+=1
        return counts

    def copy(self):
        board=object.__new__(Board); board.__dict__=self.__dict__.copy(); return board

    def push(self,move):
        parse_move(move)
        if self.outcome() is not None: raise ValueError('Game has ended')
        if move not in self.legal_moves: raise ValueError(f'Illegal Shogi action: {move}')
        mover=self.turn
        if move in GLOBAL_ACTIONS:
            self._declaration_outcome=Outcome(self.turn if move==DECLARE_WIN else None,
                'entering_king_declaration_win' if move==DECLARE_WIN else 'entering_king_declaration_no_result')
        else: self._native_moves=(*self._native_moves,to_native(move))
        self.moves=(*self.moves,move)
        for key in ('sfen','turn','pieces','hands','engine_moves','_check','declaration_status','_outcome'):
            self.__dict__.pop(key,None)
        if move not in GLOBAL_ACTIONS and int(self.sfen.split()[3])-1>=500:
            if self._extended_checker is None and self.is_check():
                self._extended_checker=mover
            elif self._extended_checker==mover and not self.is_check():
                self._extended_checker=None

    def successor(self,move):
        board=self.copy(); board.push(move); return board

    def snapshot(self):
        return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)


def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION: raise ValueError('Incompatible Shogi rules/representation')
    return Board(**observation['root'],moves=observation['moves'])
