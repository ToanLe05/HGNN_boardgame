"""PDN full-turn paths, preserving branching captures and strict main-line parsing."""
import re,hashlib
from Data.notation import games
from .rules import Board,move_name,move_path
from .topology import PDN_INDEX,PDN_SQUARES
def move_to_pdn(board,move):
    if move not in board.legal_moves:raise ValueError('Illegal full turn')
    separator='x' if board.move_data[move].captured else '-'
    return separator.join(str(PDN_INDEX[i]) for i in move_path(move))
def move_from_pdn(board,token):
    if not isinstance(token,str) or not re.fullmatch(r'\d+(?:[-xX]\d+)+',token):raise ValueError('Malformed PDN move')
    parts=list(map(int,re.split('[-xX]',token)))
    if any(not 1<=n<=32 for n in parts):raise ValueError('PDN square out of range')
    capture=bool(re.search('[xX]',token));path=tuple(PDN_SQUARES[n-1] for n in parts)
    matches=[]
    for move,info in board.move_data.items():
        if bool(info.captured)!=capture:continue
        if info.path==path or len(path)==2 and capture and (info.path[0],info.path[-1])==path:matches.append(move)
    if len(matches)!=1:raise ValueError('Ambiguous or illegal PDN full turn')
    return matches[0]
def import_pdn(text):
    rows=[]
    for headers,tokens,result in games(text):
        if headers.get('GameType','21')!='21':raise ValueError('Not English draughts')
        if 'FEN' in headers:
            from .real_data import from_fen
            board=from_fen(headers['FEN'])
        else:board=Board()
        group=hashlib.sha256((repr(headers)+repr(tokens)).encode()).hexdigest()
        for token in tokens:
            move=move_from_pdn(board,token);winner=True if result=='1-0' else False if result=='0-1' else None
            value=None if result=='*' else 0 if winner is None else 1 if winner==board.turn else -1
            rows.append(dict(game_id=group,observation=board.snapshot(),target=move,value=value,source_metadata=headers))
            board.push(move)
    return rows
