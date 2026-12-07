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

def read_game(text):
    nodes=parse_sgf(text);root=nodes[0]
    lg=root.get('RU')==['LG']
    if not lg and root.get('GM')!=['Havannah']:raise ValueError('Not Havannah HGF')
    size=int(root['SZ'][0]);board=Board(size=size);moves=[]
    for node in nodes[1:]:
        keys=[k for k in ('W','B') if k in node]
        if not keys:continue
        if len(keys)!=1 or (keys[0]=='W')!=board.turn:raise ValueError('Unexpected player order')
        move=node[keys[0]][0].lower()
        if move=='resign':break
        board.push(move);moves.append(move)
    if not moves:raise ValueError('Empty record')
    return Board(size=size),moves,dict(size=size,players={k:root.get(k) for k in ('PW','PB')},human_verified=False,little_golem_archive=bool(lg),recorded_result=root.get('RE'))
