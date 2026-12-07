"""Validate complete USI records and export policy rows without invented results."""
from pathlib import Path
import argparse,json
from .rules import Board,STARTING_SFEN

def read_records(path):
    text=Path(path).read_text(encoding='utf-8')
    return json.loads(text) if text.lstrip().startswith('[') else [json.loads(s) for s in text.splitlines() if s.strip()]

def rows_from_record(item):
    if not item.get('game_id'):raise ValueError('Independent game_id required')
    board=Board(item.get('sfen',STARTING_SFEN));rows=[]
    moves=item['moves'].split() if isinstance(item['moves'],str) else item['moves']
    if not moves:raise ValueError('Empty demonstration')
    for move in moves:
        move={'win':'declare_win','draw':'declare_draw'}.get(move,move)
        if move not in board.legal_moves:raise ValueError('Illegal recorded USI action: '+str(move))
        rows.append(dict(game_id=str(item['game_id']),observation=board.snapshot(),target=move,
                         value=None,source=item.get('source'),license=item.get('license')))
        board.push(move)
    result=item.get('result');known=result in ('sente','gote','draw')
    if result not in (None,'sente','gote','draw','no_result'):raise ValueError('Unknown recorded result')
    winner=True if result=='sente' else False if result=='gote' else None
    outcome=board.outcome()
    if known:
        if outcome is None and item.get('adjudicated')is not True:raise ValueError('External nonterminal result requires adjudicated:true')
        if outcome is not None and outcome.winner!=winner:raise ValueError('Recorded result contradicts native terminal result')
        from .rules import restore
        for row in rows:row['value']=0 if winner is None else 1 if restore(row['observation']).turn==winner else -1
    return rows

def convert(source,output):
    rows=[row for item in read_records(source) for row in rows_from_record(item)]
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(rows=len(rows),games=len({r['game_id'] for r in rows}))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(convert(args.input,args.output)))
if __name__=='__main__':main()
