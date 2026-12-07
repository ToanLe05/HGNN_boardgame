"""Replay attributed segments with the native game rules; retain source results."""
from Data.sampling import iter_rows,cli
from .rules import Board,restore

def row(board,move,seq):
    winner=seq.get('winner');meta=seq.get('metadata',{});known=winner is not None and seq.get('kind')!='puzzle'
    if seq.get('category')=='engine_game':known=bool(meta.get('value_known'))
    return dict(observation=board.snapshot(),target=move,value=(1 if winner==board.turn else -1) if known else None)
def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())

def load_puzzle_rows(folder):
    import json
    from pathlib import Path
    path=Path(folder)/'puzzle-rows.jsonl'
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        r=json.loads(line);board=restore(r['observation'])
        if r['target'] not in board.legal_moves:raise ValueError('Illegal attributed puzzle target')
        yield r
