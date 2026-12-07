"""CCPD Big5 Chinese PGN -> native legal actions and matched windows."""
import unicodedata
import re
from Data.notation import games
from Data.sampling import Audit,entries,record,make_segments,write_segments,iter_rows,cli
from .rules import Board,restore,parse_placement,endpoints

KINDS={c:k for k,chars in [('R','車车俥'),('N','馬马傌'),('B','象相'),('A','士仕'),('K','將将帥帅'),('C','炮砲包'),('P','兵卒')] for c in chars}
NUMBERS={c:i for i,c in enumerate('一二三四五六七八九',1)}


def number(c):
    c=unicodedata.normalize('NFKC',c)
    return NUMBERS[c] if c in NUMBERS else int(c)


def chinese_move(board,text):
    text=unicodedata.normalize('NFKC',text).replace('進','进').replace('後','后')
    if len(text)!=4:raise ValueError('Unsupported Chinese token: '+text)
    pieces=parse_placement(board.fen); candidates=[]
    for move in board.legal_moves:
        source,target=endpoints(move);piece=pieces[source].upper();sr,sc=divmod(source,9);tr,tc=divmod(target,9)
        file=lambda col:9-col if board.turn else col+1
        if text[0] in ('前','后','中'):
            if KINDS.get(text[1])!=piece:continue
            peers=sorted((n for n,p in pieces.items() if p.upper()==piece and p.isupper()==board.turn and n%9==sc),
                         key=lambda n:n//9,reverse=board.turn)
            if len(peers)<2:continue
            index=0 if text[0]=='前' else len(peers)-1 if text[0]=='后' else len(peers)//2
            if text[0]=='中' and len(peers)!=3:continue
            if source!=peers[index]:continue
        elif KINDS.get(text[0])!=piece or number(text[1])!=file(sc):continue
        delta=(tr-sr)*(1 if board.turn else -1)
        direction='平' if delta==0 else '进' if delta>0 else '退'
        amount=file(tc) if direction=='平' or piece in ('N','B','A') else abs(tr-sr)
        if text[2]==direction and number(text[3])==amount:candidates.append(move)
    if len(candidates)!=1:raise ValueError('Illegal/ambiguous Chinese token: '+text)
    return candidates[0]


def key(board):return ' '.join(board.fen.split()[:2])


def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    audit=Audit();sets={}
    for category,limit in (('puzzle',max_puzzles),('human_game',max_games)):
        records=[]
        for path,entry in entries(data,category):
            if len(records)>=limit:break
            try:
                parsed=list(games(path.read_bytes().decode('big5')))
                if len(parsed)!=1:raise ValueError('Expected one source game per file')
                headers,tokens,result=parsed[0];board=Board(headers['FEN']);root=board.snapshot();moves=[]
                if category=='human_game' and (not headers.get('Red') or not headers.get('Black')):raise ValueError('Need two named human players')
                if category=='human_game' and re.search(r'電腦|电脑|軟件|软件|象棋旋風|象棋旋风|象棋名手|pikafish|stockfish|xiexie|computer|engine|bot',headers['Red']+' '+headers['Black'],re.I):raise ValueError('Computer opponent marker')
                for text in tokens:
                    move=chinese_move(board,text);moves.append(move);board.push(move)
                winner=True if result=='1-0' else False if result=='0-1' else None
                records.append(record(restore(root),moves,entry,category,winner=winner,validate_winner=category=='human_game' and result in ('1-0','0-1','1/2-1/2'),
                                      result_known=result in ('1-0','0-1','1/2-1/2'),metadata=headers))
            except (ValueError,KeyError,UnicodeError) as e:audit.reject(path,e)
        sets[category]=records
    seq,report=make_segments(sets['puzzle'],sets['human_game'],restore,key,seed=seed,fallback_plies=fallback_plies)
    report['audit']=audit.as_dict();write_segments(output,seq,report);return report


def row(board,move,seq):
    value=None
    if seq['kind']!='puzzle' and seq['result_known']:value=0 if seq['winner'] is None else 1 if seq['winner']==board.turn else -1
    return dict(fen=board.root_fen,moves=list(board.moves),target=move,value=value)


def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=key)


if __name__=='__main__':cli('Xiangqi',build,load_rows)
