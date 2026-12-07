"""Strict original Ludii Cell-trial replay with capture and legal-count checks."""
import re
from .rules import Board,move_name
from .topology import N,INITIAL
HEADER=re.compile(r'^Move=\[Move:mover=(\d+),from=(\d+),to=(\d+),actions=(.*)\]$')
def read_trial(text):
    if 'Bizingo.lud' not in text.splitlines()[0]:raise ValueError('Not an original Bizingo trial')
    board=Board();setup=[0]*N;moves=[];sizes=[];metadata={}
    for line in text.splitlines():
        if line.startswith('Move='):
            match=HEADER.fullmatch(line)
            if not match:raise ValueError('Invalid trial move header')
            mover,source,target=map(int,match.group(1,2,3));actions=re.findall(r'\[([^\[\]]+)\]',match[4])
            if not 0<=source<N or not 0<=target<N:raise ValueError('Invalid site')
            if mover==0:
                add=re.fullmatch(r'Add:type=Cell,to=(\d+),what=([1-4])',actions[0]) if len(actions)==1 else None
                if not add or moves or source!=target or int(add[1])!=source or setup[source]:raise ValueError('Invalid initial placement')
                setup[source]=int(add[2]);continue
            if tuple(setup)!=INITIAL or mover!=board.player:raise ValueError('Setup/player mismatch')
            steps=[re.fullmatch(r'Move:typeFrom=Cell,from=(\d+),typeTo=Cell,to=(\d+),decision=true',a) for a in actions if a.startswith('Move:')]
            removals=[re.fullmatch(r'Remove:type=Cell,to=(\d+)',a) for a in actions if a.startswith('Remove:')]
            if len(steps)!=1 or not steps[0] or any(x is None for x in removals) or len(actions)!=len(steps)+len(removals):raise ValueError('Unknown trial effects')
            if tuple(map(int,steps[0].groups()))!=(source,target):raise ValueError('Effect endpoints mismatch')
            move=move_name(source,target);sizes.append(len(board.legal_moves));_,captures,suicide=board.resolve(move)
            expected=set(captures)|({target} if suicide else set());actual=[int(x[1]) for x in removals]
            if set(actual)!=expected or len(actual)!=len(expected):raise ValueError('Recorded capture mismatch')
            board.push(move);moves.append(move)
        elif '=' in line:
            key,value=line.split('=',1);metadata[key]=value
    recorded=[int(m[1]) for m in re.finditer(r'^LEGAL MOVES LIST SIZE = (\d+)$',text,re.M)]
    if recorded!=sizes or not moves or tuple(setup)!=INITIAL:raise ValueError('Incomplete trial or legal-count mismatch')
    outcome=board.outcome();end=metadata.get('endtype');winner=int(metadata.get('winner','-1'))
    if end=='NaturalEnd':
        if outcome is None or winner!=(1 if outcome.winner else 2):raise ValueError('Natural-end result mismatch')
        known=True
    elif end=='TurnLimit':
        if outcome is not None or winner!=0:raise ValueError('TurnLimit is censored, not a draw')
        known=False
    else:raise ValueError('Unsupported source termination')
    return moves,dict(category='engine_game',policy='random',source_endtype=end,source_winner=winner,value_known=known,
        winner=outcome.winner if known else None,decision_plies=len(moves),source_version=metadata.get('LUDII_VERSION'))
