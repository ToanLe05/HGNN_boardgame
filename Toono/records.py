"""Strict Ludii Toono text reader: validate setup, effects, legal counts, result."""
import re
from .rules import Board,move_name
from .topology import N,INITIAL
_HEADER=re.compile(r'^Move=\[Move:mover=(\d+),from=(\d+),to=(\d+),actions=(.*)\]$')
_ADD=re.compile(r'Add:type=Vertex,to=(\d+),what=([12])')
_STEP=re.compile(r'Move:typeFrom=Vertex,from=(\d+),typeTo=Vertex,to=(\d+),decision=true')
_REMOVE=re.compile(r'Remove:type=Vertex,to=(\d+)')

def read_trial(text):
    if not text.startswith('game=../Common/res/lud/board/war/replacement/eliminate/all/Toono.lud\n'):raise ValueError('Wrong game or trial format')
    b=Board();setup=[0]*N;setup_count=0;moves=[];legal_sizes=[];meta={}
    for line in text.splitlines():
        if line.startswith('Move='):
            h=_HEADER.fullmatch(line)
            if not h:raise ValueError('Unrecognized move format')
            mover,a,c=int(h[1]),int(h[2]),int(h[3]);actions=re.findall(r'\[([^\[\]]+)\]',h[4])
            if ','.join('['+s+']' for s in actions)!=h[4] or not 0<=a<N or not 0<=c<N:raise ValueError('Invalid actions/sites')
            if mover==0:
                add=_ADD.fullmatch(actions[0]) if len(actions)==1 else None
                if moves or not add or a!=c or int(add[1])!=a or setup[a]:raise ValueError('Invalid initial placement')
                setup[a]=int(add[2]);setup_count+=1;continue
            if tuple(setup)!=INITIAL or mover!=b.player:raise ValueError('Setup/mover mismatch')
            steps=[_STEP.fullmatch(s) for s in actions if s.startswith('Move:')]
            removes=[_REMOVE.fullmatch(s) for s in actions if s.startswith('Remove:')]
            if (len(steps)!=1 or not steps[0] or any(m is None for m in removes)
                    or len(actions)!=len(steps)+len(removes) or len(removes)>1):raise ValueError('Unknown/duplicate effects')
            if (int(steps[0][1]),int(steps[0][2]))!=(a,c):raise ValueError('Decision endpoints mismatch')
            move=move_name(a,c);legal_sizes.append(len(b.legal_moves));_,captured=b.resolve(move)
            if tuple(int(m[1]) for m in removes)!=captured:raise ValueError('Recorded capture mismatch')
            b.push(move);moves.append(move)
        elif '=' in line:
            key,value=line.split('=',1)
            if key.strip()!='LEGAL MOVES LIST SIZE':meta[key]=value
    recorded=[int(m[1]) for m in re.finditer(r'^LEGAL MOVES LIST SIZE = (\d+)$',text,re.M)]
    if setup_count!=12 or int(meta.get('numInitialPlacementMoves','-1'))!=12 or not moves:raise ValueError('Incomplete setup/trial')
    if recorded!=legal_sizes:raise ValueError('Legal-count mismatch')
    outcome=b.outcome();endtype=meta.get('endtype');winner=int(meta.get('winner','-1'))
    if endtype=='TurnLimit':
        if winner!=0 or outcome is not None:raise ValueError('Inconsistent TurnLimit')
        known=False
    elif endtype=='NaturalEnd':
        if outcome is None or winner!=(1 if outcome.winner else 2):raise ValueError('Winner/termination mismatch')
        known=True
    else:raise ValueError('Unsupported source termination')
    return moves,dict(category='engine_game',policy='random',source_version=meta.get('LUDII_VERSION'),
        source_endtype=endtype,source_winner=winner,value_known=known,winner=outcome.winner if known else None,
        decision_plies=len(moves),note='Observed random-game result; not minimax. TurnLimit is censored, never a draw label.')
