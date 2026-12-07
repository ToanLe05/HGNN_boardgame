"""Small, reproducible supervised experiment; bounded download, RAM-only graph cache."""
import argparse
import time
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import urllib.request

import chess
import chess.engine
import torch
import torch.nn.functional as F
from . import rules
from .actions import CLAIM_DRAW, legal_candidates, encode_candidates
from .encoding import board_to_tensor, position_key
from .hypergraphs import create_chess_hyperedges
from .config import TrainingConfig
from .session import create_session
from .checkpoints import save_checkpoint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'baseline_small'
URL = ('https://raw.githubusercontent.com/mcognetta/lichess-combined-puzzle-game-db/'
       'main/combined_puzzle_db_first_100.ndjson')


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def restore_board(row):
    board = chess.Board(row['fen'])
    for uci in row.get('history', []):
        board.push_uci(uci)
    return board


def prepare():
    OUT.mkdir(exist_ok=True)
    source = OUT / 'source_100.ndjson'
    if not source.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('Download exceeds 2 MB cap')
        source.write_bytes(raw)
    raw = source.read_bytes()
    puzzles = [json.loads(line) for line in raw.splitlines()]
    assert len(puzzles) == 100
    groups = sorted({p['game']['id'] for p in puzzles})
    random.Random(1729).shuffle(groups)
    splits = {g: ('train' if i < int(.7*len(groups)) else
                  'validation' if i < int(.85*len(groups)) else 'test')
              for i, g in enumerate(groups)}
    rows = []
    engine = chess.engine.SimpleEngine.popen_uci(TrainingConfig().stockfish_path)
    engine.configure({'Hash': 16, 'Threads': 1})
    engine_id = dict(engine.id)
    def evaluate(board):
        # Counterfactual continuation strength: do not let available claims erase losses.
        clean = chess.Board(board.fen())
        clean.halfmove_clock = 0
        engine.configure({'Clear Hash': None})
        info = engine.analyse(clean, chess.engine.Limit(nodes=5000))
        cp = info['score'].pov(clean.turn).score(mate_score=10000)
        return cp, info['pv'][0].uci()
    try:
        for i, item in enumerate(puzzles):
            puzzle = item['puzzle']
            group = item['game']['id']
            board = chess.Board(puzzle['FEN'])
            history = []
            bases = []
            for j, uci in enumerate(puzzle['Moves'].split()):
                if j < 2:
                    bases.append(board.copy(stack=True))
                if j % 2 == 1:
                    cp, _ = evaluate(board)
                    rows.append(dict(id=f"{puzzle['PuzzleId']}-{j}", group=group,
                                     split=splits[group], kind='puzzle', fen=puzzle['FEN'],
                                     history=list(history), target=uci,
                                     value=math.tanh(cp/400), teacher_cp=cp))
                board.push_uci(uci)
                history.append(uci)
                if j == 1:
                    bases.append(board.copy(stack=True))
            for j, base in enumerate(bases if rules.DRAW_CLAIMS_ENABLED else []):
                # Explicitly synthetic 50-move states, not claimed to be real game history.
                board = chess.Board(base.fen())
                board.halfmove_clock = 100
                if board.is_game_over() or not board.can_claim_draw():
                    continue
                cp, best = evaluate(board)
                if abs(cp) < 150:
                    continue  # ambiguous positions are not draw-supervision labels
                target = CLAIM_DRAW if cp <= -150 else best
                rows.append(dict(id=f"{puzzle['PuzzleId']}-claim-{j}", group=group,
                                 split=splits[group], kind='synthetic_claim', fen=board.fen(),
                                 history=[], target=target, value=max(0., math.tanh(cp/400)),
                                 teacher_cp=cp))
            if (i+1) % 20 == 0:
                print(f'Prepared {i+1}/100 puzzles; {len(rows)} positions', flush=True)
    finally:
        engine.quit()
    # Drop duplicate model-visible positions globally, keeping one group only.
    seen = set()
    filtered = []
    for row in rows:
        board = restore_board(row)
        key = (position_key(board), board.halfmove_clock)
        if key not in seen:
            seen.add(key)
            filtered.append(row)
    write_json(OUT / 'dataset.json', filtered)
    write_json(OUT / 'manifest.json', dict(source_url=URL, source_bytes=len(raw),
               sha256=hashlib.sha256(raw).hexdigest(), license='CC0-1.0',
               split_seed=1729, group_splits=splits, engine=engine_id,
               teacher_nodes=5000, draw_margin_cp=150, duplicate_rows_removed=len(rows)-len(filtered),
               notes='First 100 public sample, not random population sample. Synthetic claims use halfmove=100.'))
    print(f'Saved {len(filtered)} positions', flush=True)


def puzzle_rows(rows):
    """Exclude all synthetic claim states, including their claim-floored values."""
    return [r for r in rows if r["kind"] == "puzzle" and r["target"] != CLAIM_DRAW]


def cache_row(row):
    board = restore_board(row)
    moves = legal_candidates(board)
    names = [m if m == CLAIM_DRAW else m.uci() for m in moves]
    return dict(row=row, state=board_to_tensor(board), H=create_chess_hyperedges(board),
                candidates=encode_candidates(board, moves), target=names.index(row['target']),
                names=names, value=row['value'])


def forward(agent, sample):
    return agent(sample['state'], sample['H'], sample['candidates'])


@torch.no_grad()
def evaluate(agent, samples):
    agent.eval()
    loss = correct = top3 = mse = mae = random_acc = 0.
    labelled = 0
    claim_tp = claim_fn = claim_fp = claim_tn = 0
    for sample in samples:
        logits, value = forward(agent, sample)
        target = sample['target']
        loss += F.cross_entropy(logits[None], torch.tensor([target])).item()
        predicted = logits.argmax().item()
        correct += predicted == target
        top3 += target in logits.topk(min(3, len(logits))).indices.tolist()
        if sample.get('value') is not None:
            error = value.item() - sample['value']
            mse += error**2
            mae += abs(error)
            labelled += 1
        random_acc += 1 / len(logits)
        if sample['row']['kind'] == 'synthetic_claim':
            yes = sample['names'][predicted] == CLAIM_DRAW
            truth = sample['names'][target] == CLAIM_DRAW
            claim_tp += yes and truth
            claim_fn += not yes and truth
            claim_fp += yes and not truth
            claim_tn += not yes and not truth
    n = len(samples)
    if not n:
        raise ValueError("Cannot evaluate an empty split")
    return dict(n=n, cross_entropy=loss/n, top1=correct/n, top3=top3/n,
                value_mse=mse/labelled if labelled else None,
                value_mae=mae/labelled if labelled else None, value_labels=labelled,
                positions=n, accuracy=correct/n, random_top1=random_acc/n,
                claim_tp=claim_tp, claim_fn=claim_fn, claim_fp=claim_fp, claim_tn=claim_tn)


def run(epochs=50, seeds=(17, 29), output=None, config_path=None):
    if epochs < 1 or not seeds:
        raise ValueError("Positive epochs and at least one seed required")
    destination = Path(output) if output else ROOT / "baseline_puzzles"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "supervised_best.pt").exists():
        raise FileExistsError("Use a fresh output directory; existing results are preserved")
    torch.set_num_threads(2)
    network_settings = json.loads(Path(config_path or ROOT.parent/'agent_config.json').read_text(encoding='utf-8'))
    rows = json.loads((OUT / 'dataset.json').read_text(encoding='utf-8'))
    rows = puzzle_rows(rows)
    cached = [cache_row(r) for r in rows]
    splits = {s: [x for x in cached if x['row']['split'] == s]
              for s in ('train', 'validation', 'test')}
    results = []
    winner = None
    winner_loss = float('inf')
    for seed in seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        session = create_session(TrainingConfig(**network_settings))
        initial = {s: evaluate(session.agent, data) for s, data in splits.items() if s != 'test'}
        # Preserve initial weights; evaluate test only after model/epoch selection.
        initial_agent = copy.deepcopy(session.agent)
        best_loss = float('inf')
        best = None
        curve = []
        training_started=time.perf_counter();supervised_updates=0;training_examples=0
        for epoch in range(1, epochs+1):
            session.agent.train()
            order = list(splits['train'])
            rng.shuffle(order)
            for start in range(0, len(order), 16):
                session.optimizer.zero_grad()
                losses = []
                for sample in order[start:start+16]:
                    logits, value = forward(session.agent, sample)
                    losses.append(F.cross_entropy(logits[None], torch.tensor([sample['target']])) +
                                  .5 * F.mse_loss(value.squeeze(), torch.tensor(sample['value'])))
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(session.agent.parameters(), 2.)
                session.optimizer.step()
                supervised_updates+=1;training_examples+=len(order[start:start+16])
            val = evaluate(session.agent, splits['validation'])
            train = evaluate(session.agent, splits['train'])
            curve.append(dict(epoch=epoch, train=train, validation=val,training_seconds=time.perf_counter()-training_started,
                              supervised_updates=supervised_updates,training_examples=training_examples,environment_steps=0))
            if val['cross_entropy'] < best_loss:
                best_loss = val['cross_entropy']
                best = (epoch, copy.deepcopy(session.agent.state_dict()),
                        copy.deepcopy(session.optimizer.state_dict()))
            if epoch % 10 == 0:
                print(f"Seed {seed} epoch {epoch}: train CE={train['cross_entropy']:.3f} "
                      f"acc={train['top1']:.3f}; val CE={val['cross_entropy']:.3f} acc={val['top1']:.3f}", flush=True)
        session.agent.load_state_dict(best[1])
        session.optimizer.load_state_dict(best[2])
        result = dict(seed=seed, best_epoch=best[0], initial=initial, curve=curve,
                      final={s: evaluate(session.agent, data) for s, data in splits.items() if s != 'test'})
        # Select seeds by validation only. Keep compact results for all seeds.
        if best_loss < winner_loss:
            winner_loss = best_loss
            winner = (session, seed, initial_agent)
        results.append(result)
    session, selected_seed, initial_agent = winner
    test = splits['test']
    from .metrics import validation_metrics
    report = dict(validation_standard=validation_metrics(session.agent,splits['validation']),epochs=epochs, selected_seed=selected_seed, results=results,
                  test_initial=evaluate(initial_agent, test), test_final=evaluate(session.agent, test),
                  test_initial_by_kind={k: evaluate(initial_agent, [x for x in test if x['row']['kind']==k])
                                        for k in sorted({x['row']['kind'] for x in test})},
                  test_by_kind={k: evaluate(session.agent, [x for x in test if x['row']['kind']==k])
                                for k in sorted({x['row']['kind'] for x in test})},
                  counts={s: len(x) for s,x in splits.items()}, hidden_dim=session.config.hidden_dim,
                  network_config=session.config.network_config(),
                  value_perspective='side to move; puzzle positions only',
                  representation_version=rules.REPRESENTATION_VERSION, draw_claims_enabled=False,
                  selection='lowest validation cross entropy; test evaluated only after selection')
    predictions = []
    for sample in test:
        with torch.no_grad(): logits, value = forward(session.agent, sample)
        predictions.append(dict(id=sample['row']['id'], kind=sample['row']['kind'],
                                target=sample['row']['target'], predicted=sample['names'][logits.argmax().item()],
                                predicted_value=value.item(), teacher_cp=sample['row']['teacher_cp']))
    report['learning_checks'] = {
        'test_ce_lower_than_initial': report['test_final']['cross_entropy'] < report['test_initial']['cross_entropy'],
        'test_accuracy_above_initial': report['test_final']['top1'] > report['test_initial']['top1'],
        'test_accuracy_above_random': report['test_final']['top1'] > report['test_final']['random_top1'],
    }
    report['dataset_sha256'] = hashlib.sha256((OUT / 'dataset.json').read_bytes()).hexdigest()
    report['claim_calibration'] = {'enabled': False}
    write_json(destination / 'test_predictions.json', predictions)
    write_json(destination / 'metrics.json', report)
    save_checkpoint(session, destination / 'supervised_best.pt')
    print(json.dumps({k: v for k,v in report.items() if k != 'results'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--output', default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    if args.prepare: prepare()
    if args.train: run(args.epochs, output=args.output, config_path=args.config)
