"""Attributed PDN setup/move decoding and source-grouped sequence loading."""
import re
from .rules import Board,restore
from .topology import PDN_SQUARES
from .pdn import move_from_pdn
from Data.sampling import record,iter_rows,cli,entries,Audit,make_segments,write_segments
def from_fen(fen):
    match=re.fullmatch(r'([BW]):W([^:]*):B([^:.]*)\.?',fen)
    if not match:raise ValueError('Invalid draughts FEN')
    points=[0]*64
    for owner,text in ((2,match[2]),(1,match[3])):
        for token in text.split(',') if text else []:
            king=token.startswith('K');number=int(token[1:] if king else token)
            if not 1<=number<=32 or points[PDN_SQUARES[number-1]]:raise ValueError('Invalid/duplicate FEN square')
            points[PDN_SQUARES[number-1]]=owner+2 if king else owner
    return Board(points,turn=match[1]=='B')
def parse(headers,tokens,result,entry,category):
    board=from_fen(headers['FEN']) if 'FEN' in headers else Board();copy=board.copy();moves=[]
    for token in tokens:move=move_from_pdn(copy,token);copy.push(move);moves.append(move)
    winner=True if result in ('1-0','2-0') else False if result in ('0-1','0-2') else None
    return record(board,moves,entry,category,winner=winner,metadata=headers)
def row(board,move,seq):
    winner=seq.get('winner');value=None if seq['kind']=='puzzle' else 0 if winner is None else 1 if winner==board.turn else -1
    return dict(observation=board.snapshot(),target=move,value=value)
def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())
def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    from Data.notation import games
    sets={'puzzle':[],'human_game':[]};audit=Audit()
    for kind,limit in [('puzzle',max_puzzles),('human_game',max_games)]:
        for path,entry in entries(data,kind):
            for headers,moves,result in games(path.read_text(encoding='utf-8-sig')):
                if len(sets[kind])>=limit:break
                try:sets[kind].append(parse(headers,moves,result,entry,kind))
                except ValueError as exc:audit.reject(path,exc)
    seq,report=make_segments(sets['puzzle'],sets['human_game'],restore,lambda b:b.position_key(),seed,fallback_plies)
    report['audit']=audit.as_dict();write_segments(output,seq,report);return report
if __name__=='__main__':cli('Checker',build,load_rows)
