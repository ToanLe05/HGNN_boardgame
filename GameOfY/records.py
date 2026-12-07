"""Strict Boardspace SGF dialect (P0/P1 properties), not a Go parser."""
import re
from .rules import Board

def parse_sgf(text):
    nodes=[];i=0;depth=0;closed=False
    while i<len(text):
        c=text[i]
        if c.isspace():i+=1;continue
        if c=='(':
            if depth or closed:raise ValueError('Variations/collections are not accepted as game demonstrations')
            depth=1;i+=1;continue
        if c==')':
            if depth!=1:raise ValueError('Unbalanced SGF')
            depth=0;closed=True;i+=1;continue
        if depth!=1:raise ValueError('Text outside SGF tree')
        if c==';':nodes.append({});i+=1;continue
        m=re.match(r'[A-Z][A-Z0-9]*',text[i:])
        if not m or not nodes:raise ValueError('Invalid SGF property')
        key=m.group();i+=len(key);values=[]
        while True:
            while i<len(text) and text[i].isspace():i+=1
            if i>=len(text) or text[i]!='[':break
            i+=1;value=[]
            while i<len(text) and text[i]!=']':
                if text[i]=='\\':
                    i+=1
                    if i>=len(text):raise ValueError('Truncated SGF escape')
                    if text[i] in '\r\n':
                        first=text[i];i+=1
                        if i<len(text) and text[i] in '\r\n' and text[i]!=first:i+=1
                        continue
                value.append(text[i]);i+=1
            if i>=len(text):raise ValueError('Unterminated SGF value')
            i+=1;values.append(''.join(value))
        if not values:raise ValueError('SGF property has no value')
        nodes[-1].setdefault(key,[]).extend(values)
    if depth or not closed or not nodes:raise ValueError('Incomplete SGF')
    return nodes

def boardspace_game(text):
    nodes=parse_sgf(text);root=nodes[0]
    if root.get('GM')!=['Y']:raise ValueError('Not The Game of Y')
    setup=root.get('SU',[''])[0].split()
    if len(setup)!=4 or setup[0].lower()!='y' or setup[1]!='2' or setup[3]!='100':raise ValueError('Unsupported Boardspace setup/revision')
    if root.get('CM') not in (['0,1'],['1,0']):raise ValueError('Unsupported color map')
    names=[]
    for key in ('P0','P1'):
        value=root.get(key,[''])[0];m=re.fullmatch(r'id\s+"([^"]+)"',value)
        if not m:raise ValueError('Missing registered player identifier')
        names.append(m.group(1))
    category='human_game' if all(not re.search(r'bot|guest|robot',name,re.I) for name in names) else 'mixed_game'
    if names[0]==names[1]:raise ValueError('Same account on both sides')
    result=root.get('RE',[''])[0];winner_id=None
    for k,name in enumerate(names):
        if result=='Game won by '+name:winner_id=k
    if winner_id is None:raise ValueError('Unresolved/unrecorded winner')
    board=Board(variant='kadon93');moves=[];first_id=None;pending=None;ended=False
    for node in nodes[1:]:
        for actor_key,values in node.items():
            if actor_key not in ('P0','P1'):continue
            actor=int(actor_key[1]);value=values[0]
            if value.startswith('time '):continue
            m=re.fullmatch(r'\d+\s+(\w+)\s*(.*)',value)
            if not m:raise ValueError('Malformed move command')
            command,arg=m.groups();command=command.lower()
            if command=='start':
                if first_id is not None or moves or arg not in ('P0','P1'):raise ValueError('Bad Start')
                first_id=int(arg[1]);continue
            if first_id is None:raise ValueError('Move before Start')
            if command=='done':
                if pending!=actor:raise ValueError('Done does not confirm previous action')
                pending=None;continue
            if ended or pending is not None:raise ValueError('Action after end/unconfirmed action')
            expected=first_id if board.turn else 1-first_id
            if actor!=expected:raise ValueError('Recorded actor contradicts turn')
            if command=='dropb':
                parts=arg.split()
                if len(parts)!=2 or not re.fullmatch('[A-M]',parts[0]) or not parts[1].isdigit():raise ValueError('Invalid Dropb')
                move=parts[0].lower()+str(int(parts[1]));board.push(move);moves.append(move);pending=actor
            elif command=='swap':board.push('swap');moves.append('swap');pending=actor
            elif command in ('resign','gameoverontime'):
                if command=='resign' and winner_id==actor:raise ValueError('Resigning player listed as winner')
                ended=True;pending=actor
            else:raise ValueError('Unsupported command: '+command)
    if first_id is None or pending is not None or not moves:raise ValueError('Incomplete move history')
    winner=winner_id==first_id
    if board.outcome() is not None and board.outcome().winner!=winner:raise ValueError('Source winner contradicts connected component')
    return dict(board=Board(variant='kadon93'),moves=moves,winner=winner,category=category,
        metadata=dict(players=names,first_actor=first_id,recorded_result=result,date=root.get('DT',[''])[0],
            board_variant='kadon93',source_game_id=root.get('GN',[''])[0],terminal_connection=board.outcome() is not None))
