"""Standard two-king puzzles and human Lishogi exports; no invented tsume king."""
import json
from Data.sampling import Audit,entries,record,make_segments,write_segments,iter_rows,cli
from .rules import Board,restore,STARTING_SFEN


def puzzle(item,entry):
    if 'initialSfen' in item:
        board=Board(item['initialSfen'])
        if item.get('initialUsi'):board.push(item['initialUsi'])
        moves=item['solution']
    else:
        if not item.get('status',{}).get('solution_verified'):raise ValueError('Unverified classical problem')
        board=Board(item.get('corrected_sfen') or item['sfen']);moves=item['solution_usi']
    return record(board,moves,entry,'puzzle',winner=None,source_game_id=('lishogi:'+item['gameId']) if item.get('gameId') else None,metadata=dict(
        puzzle_id=item['id'],themes=item.get('themes'),author=item.get('author'),game_id=item.get('gameId'),
        note='Only standard two-king positions replay-legal under the runtime are accepted'))


def human(item,entry):
    if item.get('variant')!='standard':raise ValueError('Not standard Shogi')
    if item.get('status') not in ('mate','resign','outoftime','draw','stalemate','variantEnd','cheat'):
        raise ValueError('Unfinished/aborted game')
    if item.get('status')=='cheat':raise ValueError('Flagged assistance; not human demonstration')
    if item.get('winner') not in ('sente','gote') and item.get('status')!='draw':raise ValueError('Missing recorded winner; do not infer a draw')
    for side in ('sente','gote'):
        player=item['players'][side];user=player.get('user',{})
        if player.get('aiLevel') is not None or not user.get('id') or user.get('title')=='BOT' or user.get('bot'):
            raise ValueError('Require two registered non-BOT accounts and no AI player')
    board=Board(item.get('initialSfen',STARTING_SFEN));moves=item['moves'].split()
    winner=True if item.get('winner')=='sente' else False if item.get('winner')=='gote' else None
    return record(board,moves,entry,'human_game',winner=winner,validate_winner=True,source_game_id='lishogi:'+item['id'],
        metadata={k:item.get(k) for k in ('id','players','status','winner','createdAt')})


def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    audit=Audit();sets={}
    for kind,limit,parser in (('puzzle',max_puzzles,puzzle),('human_game',max_games,human)):
        records=[];seen=set()
        for path,entry in entries(data,kind):
            if len(records)>=limit:break
            if path.suffix=='.jsonl':items=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
            else:
                data_json=json.loads(path.read_text(encoding='utf-8'));items=data_json.get('puzzles',[data_json])
            for item in items:
                if len(records)>=limit:break
                if item.get('id') in seen:continue
                seen.add(item.get('id'))
                try:records.append(parser(item,entry))
                except (ValueError,KeyError) as e:audit.reject(str(path)+':'+str(item.get('id')),e)
        sets[kind]=records
    seq,report=make_segments(sets['puzzle'],sets['human_game'],restore,lambda b:b.position_key(),seed=seed,fallback_plies=fallback_plies)
    report['audit']=audit.as_dict();write_segments(output,seq,report);return report


def row(board,move,seq):
    value=None
    if seq['kind']!='puzzle':value=0 if seq['winner'] is None else 1 if seq['winner']==board.turn else -1
    return dict(observation=board.snapshot(),target=move,value=value)


def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())


if __name__=='__main__':cli('Shogi',build,load_rows)
