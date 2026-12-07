"""Grouped supervised dataset preparation, policy/value learning and evaluation.

Input JSON/JSONL: game_id, observation (root+history), target (legal move),
optional value in [-1,1] from side to move. None means policy-only. Source/license remain user-supplied metadata.
No dataset or engine download and no fabricated teacher scores.
"""
import time
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from .rules import Board, restore, REPRESENTATION_VERSION
from .environment import GoEnvironment
from .policy import forward as model_forward
from .checkpoints import save_checkpoint
from .session import create_session
from .config import TrainingConfig, GO_ROOT


def read_rows(path):
    text = Path(path).read_text(encoding='utf-8')
    return json.loads(text) if text.lstrip().startswith('[') else [json.loads(line) for line in text.splitlines() if line.strip()]


def cache_row(row):
    board = restore(row['observation'])
    obs = GoEnvironment(board).observe()
    if row['target'] not in obs['moves']:
        raise ValueError('Supervised target must be a legal nonterminal move')
    value = row.get('value')
    if value is not None and (not isinstance(value,(int,float)) or not math.isfinite(value) or not -1 <= value <= 1):
        raise ValueError('Value must be finite and in [-1,1], from side to move')
    return dict(observation=obs, target=obs['moves'].index(row['target']), value=None if value is None else float(value), row=row)


def prepare(source, output, seed=1729):
    rows=read_rows(source)
    if not rows: raise ValueError('Empty dataset')
    for row in rows: cache_row(row)
    groups=sorted({str(r['game_id']) for r in rows})
    random.Random(seed).shuffle(groups)
    if len(groups)<3: raise ValueError('Need at least three independent source games')
    n_train=max(1,min(len(groups)-2,int(.7*len(groups))))
    n_validation=max(1,min(len(groups)-n_train-1,int(.15*len(groups))))
    splits={g:'train' if i<n_train else 'validation' if i<n_train+n_validation else 'test'
            for i,g in enumerate(groups)}
    # First group by source game, then retain cross-split duplicate positions
    # only in the earlier split. Common empty-board/opening positions must not
    # join every SGF game into one inseparable component.
    owner={}; prepared=[]; dropped=0
    for split in ('train','validation','test'):
        for row in rows:
            if splits[str(row['game_id'])]!=split: continue
            key=restore(row['observation']).position_key()
            if key in owner and owner[key]!=split:
                dropped+=1; continue
            owner[key]=split
            prepared.append(dict(row,split=split))
    counts={s:sum(r['split']==s for r in prepared) for s in ('train','validation','test')}
    if any(n==0 for n in counts.values()):
        raise ValueError('Duplicate filtering emptied a split; provide more independent positions/games')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(prepared,indent=2),encoding='utf-8')
    manifest=dict(source=str(Path(source).resolve()),sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        seed=seed,representation=REPRESENTATION_VERSION,counts=counts,
        grouping='source game_id; cross-split board+turn duplicates retained in train then validation then test',
        dropped_cross_split_positions=dropped)
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return prepared


def validate_splits(rows):
    games, positions = {}, {}
    for row in rows:
        split = row['split']
        if split not in ('train','validation','test'):
            raise ValueError('Unknown split')
        board = restore(row['observation'])
        for mapping,key in ((games,str(row['game_id'])), (positions,board.position_key())):
            if key in mapping and mapping[key] != split:
                raise ValueError('Game or position leaks across splits')
            mapping[key] = split


def forward(agent, sample):
    return model_forward(agent, sample['observation'])


@torch.no_grad()
def evaluate(agent, samples):
    if not samples: raise ValueError('Empty evaluation split')
    agent.eval()
    ce = mse = mae = correct = labelled = 0
    for sample in samples:
        logits, value = forward(agent,sample)
        ce += float(F.cross_entropy(logits[None],torch.tensor([sample['target']],device=logits.device)))
        if sample['value'] is not None:
            mse += float((value.squeeze()-sample['value']).square()); mae += abs(float(value.squeeze())-sample['value']); labelled += 1
        correct += int(logits.argmax()) == sample['target']
    return dict(positions=len(samples), accuracy=correct/len(samples), cross_entropy=ce/len(samples), value_mse=mse/labelled if labelled else None, value_mae=mae/labelled if labelled else None, value_labels=labelled)


def train(dataset, output, *, epochs=50, seed=1729, config=None, batch_size=16, evaluate_test=True):
    if epochs < 1 or batch_size < 1: raise ValueError('epochs/batch_size must be positive')
    rows = read_rows(dataset)
    validate_splits(rows)
    sets = {s:[cache_row(r) for r in rows if r['split']==s] for s in ('train','validation','test')}
    if any(not samples for samples in sets.values()): raise ValueError('All three splits are required')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    boards=[restore(row['observation']) for row in rows]
    settings={(b.size,b.komi) for b in boards}
    if len(settings)!=1: raise ValueError('Train one board size/komi per run')
    size,komi=settings.pop()
    if config is not None and (config.board_size,config.komi)!=(size,komi):
        raise ValueError('Dataset/config board size or komi mismatch')
    session = create_session(config or TrainingConfig(hidden_dim=64,board_size=size,komi=komi))
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    best, history = math.inf, []
    training_started=time.perf_counter();supervised_updates=0;training_examples=0
    for epoch in range(epochs):
        session.agent.train()
        rng.shuffle(sets['train'])
        for start in range(0,len(sets['train']),batch_size):
            batch = sets['train'][start:start+batch_size]
            session.optimizer.zero_grad()
            for sample in batch:
                logits,value = forward(session.agent,sample)
                loss = F.cross_entropy(logits[None],torch.tensor([sample['target']]))
                if sample['value'] is not None: loss = loss + .5*(value.squeeze()-sample['value']).square()
                (loss/len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(session.agent.parameters(),1.)
            session.optimizer.step()
            supervised_updates+=1;training_examples+=len(batch)
            session.policy_version += 1
        metrics = evaluate(session.agent,sets['validation'])
        history.append(dict(epoch=epoch+1,training_seconds=time.perf_counter()-training_started,
                            supervised_updates=supervised_updates,training_examples=training_examples,environment_steps=0,**metrics))
        if metrics['cross_entropy'] < best:
            best = metrics['cross_entropy']
            save_checkpoint(session,output/'supervised_best.pt')
    from .checkpoints import load_checkpoint
    load_checkpoint(session,output/'supervised_best.pt')
    from .metrics import validation_metrics
    report = dict(validation_standard=validation_metrics(session.agent,sets['validation']),seed=seed, history=history, validation=evaluate(session.agent,sets['validation']),
        test=evaluate(session.agent,sets['test']) if evaluate_test else None, representation=REPRESENTATION_VERSION,
        dataset_sha256=hashlib.sha256(Path(dataset).read_bytes()).hexdigest())
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return session,report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path, metavar='SOURCE')
    parser.add_argument('--dataset',type=Path,default=GO_ROOT/'data'/'dataset.json')
    parser.add_argument('--output',type=Path,default=GO_ROOT/'baseline')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--seed',type=int,default=1729)
    args = parser.parse_args()
    if args.prepare: prepare(args.prepare,args.dataset,args.seed)
    if args.train:
        _,report = train(args.dataset,args.output,epochs=args.epochs,seed=args.seed)
        print(json.dumps(report['test'],indent=2))
    if not args.prepare and not args.train: parser.error('use --prepare SOURCE and/or --train')


if __name__ == '__main__': main()
