"""Validate the small experiment's data boundary and input/label separation."""
import json
from pathlib import Path
import unittest
import torch
from Chess.actions import CLAIM_DRAW
from Chess.supervised import restore_board, cache_row


class BaselineDataTests(unittest.TestCase):
    def test_downloaded_dataset_split_and_legal_labels(self):
        path = Path(__file__).resolve().parents[1] / 'baseline_small/dataset.json'
        if not path.exists(): self.skipTest('Run supervised --prepare to check local dataset')
        rows = json.loads(path.read_text(encoding='utf-8'))
        groups = {}
        for row in rows:
            self.assertEqual(groups.setdefault(row['group'], row['split']), row['split'])
            board = restore_board(row)
            self.assertTrue(board.is_valid())
            if row['target'] == CLAIM_DRAW:
                self.assertTrue(board.can_claim_draw())
                self.assertLessEqual(row['teacher_cp'], -150)
            else:
                self.assertIn(board.parse_uci(row['target']), board.legal_moves)
        for split in ('train', 'validation', 'test'):
            claims = [r for r in rows if r['split']==split and r['kind']=='synthetic_claim']
            self.assertTrue(any(r['target']==CLAIM_DRAW for r in claims))
            self.assertTrue(any(r['target']!=CLAIM_DRAW for r in claims))
        row = rows[0]
        modified = dict(row, value=-row['value'], teacher_cp=-row['teacher_cp'])
        a, b = cache_row(row), cache_row(modified)
        self.assertTrue(torch.equal(a['state'], b['state']))
        for k in a['candidates']:
            self.assertTrue(torch.equal(a['candidates'][k], b['candidates'][k]))


if __name__ == '__main__': unittest.main()
