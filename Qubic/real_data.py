"""Load unchanged Patashnik/Thompson strategic recommendations for standard76.

Static proof-dictionary positions are analysis labels, not complete puzzles
or recorded human games. No sequence/history or exact value is invented.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from Data.sampling import Audit, entries, write_segments, iter_rows, identity
from .rules import Board, restore, move_name
from .symmetry import canonical_key

def decode(line):
    match = re.fullmatch(r'([xo0-9]*) ([0-9]+)', line)
    if match is None:
        raise ValueError('Invalid dictionary position/move line')
    encoded, target = match.groups()
    points = []
    for token in re.findall(r'[xo]|[0-9]+', encoded):
        if token in ('x', 'o'):
            points.append(1 if token == 'x' else 2)
        else:
            count = int(token)
            if not 1 <= count <= 64:
                raise ValueError('Invalid empty run')
            points.extend([0]*count)
        if len(points) > 64:
            raise ValueError('Encoded position exceeds 64 sites')
    points.extend([0]*(64-len(points)))
    board = Board(points=points, turn=True, variant='standard76')
    move = move_name(int(target))
    if move not in board.legal_moves:
        raise ValueError('Dictionary recommendation must be a legal nonterminal placement')
    return board, move

def build(data, output, max_positions=5000, seed=1729):
    if type(max_positions) is not int or max_positions < 3:
        raise ValueError('Need at least 3 positions')
    records, audit = [], Audit()
    for path, source in entries(data, 'strategy_dictionary'):
        text = path.read_text(encoding='utf-8')
        body = text.split('-----------------------------------------\n', 1)[1]
        for number, line in enumerate(body.splitlines(), 1):
            if not line or len(records) >= max_positions:
                continue
            try:
                board, move = decode(line)
                root = board.snapshot()
                key = canonical_key(board)
                group = 'qubic-dictionary:'+hashlib.sha256(repr(key).encode()).hexdigest()
                records.append(dict(root=root, moves=[move], prefix=[], start_ply=0,
                    reference_plies=1, reference_id='one_published_strategic_move_not_puzzle_length',
                    game_id=group, record_id=identity(root, [move]), sequence_id=group+'-'+str(number),
                    kind='analysis', category='published_strategy', solver=True, source=source,
                    metadata=dict(dictionary_line=number, original_line=line,
                                  variant='standard76', value_policy='policy-only')))
            except (ValueError, KeyError) as error:
                audit.reject(f'{path}:{number}', error)
    groups = sorted({record['game_id'] for record in records})
    random.Random(seed).shuffle(groups)
    if len(groups) < 3:
        raise ValueError('Need 3 distinct canonical position groups')
    train = max(1, min(len(groups)-2, int(.7*len(groups))))
    validation = max(1, min(len(groups)-train-1, int(.15*len(groups))))
    splits = {g: 'train' if i < train else 'validation' if i < train+validation else 'test'
              for i, g in enumerate(groups)}
    for record in records:
        record['split'] = splits[record['game_id']]
    report = dict(positions=len(records), canonical_groups=len(groups), human_games=0, puzzles=0,
        strategic_analysis_positions=len(records), audit=audit.as_dict(), seed=seed, variant='standard76',
        counts=dict(Counter(r['split'] for r in records)), kinds={'analysis':len(records)},
        split_policy='192-automorphism canonical position groups from ONE proof dictionary; not independent games/books',
        value_policy='policy-only; no forced-sequence reconstruction or numeric engine values',
        history='static positions only; no source move order exists',
        window_policy='one unchanged published strategic recommendation; no human opening/ending windows',
        attribution='Oren Patashnik (1976–77); dictionary form Ken Thompson (1978); copyright 1988; hosted by Kevin O\'Gorman')
    write_segments(output, records, report)
    return report

def row(board, move, sequence):
    return dict(observation=board.snapshot(), target=move, value=None)

def load_rows(path, split=None):
    return iter_rows(path, restore, row, split, position_key=canonical_key)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1]/'Data/Qubic')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-positions', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--export-rows', type=Path)
    args = parser.parse_args()
    output = args.output or args.data/'segments.jsonl'
    report = build(args.data, output, args.max_positions, args.seed)
    if args.export_rows:
        args.export_rows.parent.mkdir(parents=True, exist_ok=True)
        args.export_rows.write_text(''.join(json.dumps(r)+'\n' for r in load_rows(output)))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
