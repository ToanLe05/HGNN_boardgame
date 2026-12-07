"""Replay attributed segments with the native game rules; retain source results."""
from Data.sampling import iter_rows,cli
from .rules import Board,restore

def row(board,move,seq):
    winner=seq.get('winner');meta=seq.get('metadata',{});known=seq.get('result_known',winner is not None) and seq.get('kind')!='puzzle'
    if seq.get('category')=='engine_game':known=bool(meta.get('value_known'))
    return dict(observation=board.snapshot(),target=move,value=(0 if winner is None else 1 if winner==board.turn else -1) if known else None)
def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())

def documents(folder):
    from pathlib import Path
    import zipfile
    folder=Path(folder)
    for p in sorted(folder.rglob('*.sgf')):yield str(p),p.read_text(encoding='utf-8-sig'),{'path':str(p)}
    for p in sorted(folder.glob('*.zip')):
        with zipfile.ZipFile(p) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith('.sgf'):yield name,z.read(name).decode('utf-8-sig'),{'archive':str(p),'member':name}

if __name__=='__main__':
    from Data.export_existing import export_cli
    export_cli('GameOfY',load_rows)
