"""Replay attributed segments with the native game rules; retain source results."""
from Data.sampling import iter_rows,cli
from .rules import Board,restore

def row(board,move,seq):
    winner=seq.get('winner');meta=seq.get('metadata',{});known=seq.get('result_known',winner is not None) and seq.get('kind')!='puzzle'
    if seq.get('category')=='engine_game':known=bool(meta.get('value_known'))
    return dict(observation=board.snapshot(),target=move,value=(0 if winner is None else 1 if winner==board.turn else -1) if known else None)
def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())

if __name__=='__main__':
    from Data.export_existing import export_cli
    export_cli('MiniHexchess',load_rows)
