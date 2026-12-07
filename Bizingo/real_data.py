"""Public engine-trial loader; no human/puzzle or draw labels are invented.

Two independent trials permit train/validation only. With >=3 independent
records, the loader also creates test. Common positions discard whole windows.
"""
import hashlib,json,random
from pathlib import Path
from Data.sampling import entries,record,write_segments,iter_rows,identity,cli
from .rules import Board,restore
from .records import read_trial
REQUIRED_SPLITS=('train','validation')

def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    if type(fallback_plies) is not int or fallback_plies<1:raise ValueError('No puzzle reference: choose explicit --fallback-plies')
    games=[]
    for path,entry in entries(data,'engine_game'):
        if len(games)>=max_games:break
        moves,meta=read_trial(path.read_text(encoding='utf-8'));games.append(record(Board(),moves,entry,'engine_game',winner=meta['winner'],metadata=meta))
    if len(games)<2:raise ValueError('Need at least two independent source records')
    if len({r['record_id'] for r in games})!=len(games):raise ValueError('Duplicate source trajectories')
    groups=sorted(g['game_id'] for g in games);random.Random(seed).shuffle(groups)
    n_train=1 if len(groups)==2 else max(1,min(len(groups)-2,int(.7*len(groups))))
    n_val=1 if len(groups)==2 else max(1,min(len(groups)-n_train-1,int(.15*len(groups))))
    splits={g:'train' if i<n_train else 'validation' if i<n_train+n_val else 'test' for i,g in enumerate(groups)}
    seqs=[];owners={};duplicates=short=0
    for split in ('train','validation','test'):
        for game in games:
            if splits[game['game_id']]!=split:continue
            length=fallback_plies;total=len(game['moves'])
            if total<2*length:short+=1;continue
            for kind,start in [('opening',0),('ending',total-length)]:
                b=restore(game['root'])
                for move in game['moves'][:start]:b.push(move)
                keys=[]
                for move in game['moves'][start:start+length]:keys.append(b.position_key());b.push(move)
                if any(k in owners and owners[k]!=split for k in keys):duplicates+=1;continue
                owners.update({k:split for k in keys})
                seqs.append(dict(game,kind=kind,split=split,prefix=game['moves'][:start],start_ply=start,
                    moves=game['moves'][start:start+length],reference_plies=length,reference_id='explicit_fallback',
                    sequence_id=identity(game['root'],game['moves'][:start+length])+'-'+kind))
    counts={s:sum(x['split']==s for x in seqs) for s in ('train','validation','test')}
    if not counts['train'] or not counts['validation']:raise ValueError('Filtering emptied train/validation')
    report=dict(engine_games=len(games),human_games=0,puzzles=0,segments=len(seqs),counts=counts,
        seed=seed,reference_plies=fallback_plies,reference='explicit fallback, no puzzle equivalence',
        cross_split_duplicate_segments_removed=duplicates,short_games_excluded=short,
        test_status='unavailable: only two independent source games' if len(groups)==2 else 'independent source groups',
        ending='last recorded plies, not a material endgame; TurnLimit censored',value_labels=0,
        split_policy='whole source game; discard entire later window on exact cross-split position duplicate')
    write_segments(output,seqs,report);return report

def row(b,move,s):
    known=s['metadata']['value_known'];winner=s['winner']
    return dict(observation=b.snapshot(),target=move,value=(1 if winner==b.turn else -1) if known else None)

def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())
if __name__=='__main__':cli('Bizingo',build,load_rows)
