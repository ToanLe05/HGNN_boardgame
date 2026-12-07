"""Output-directory contracts for the restored suite orchestrator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Experiments.suite import run_suite


class SuiteDefaultsTests(unittest.TestCase):
    def test_null_output_chooses_a_fresh_project_directory(self):
        # No games isolates filesystem/config orchestration from training work.
        settings = dict(output=None, train_games=[], test_games=[], modes=[])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('Experiments.suite.OUTPUT_ROOT', root, create=True):
                result = run_suite(settings)
            self.assertEqual(result['status'], 'completed')
            protocols = list(root.glob('suite_*/suite_protocol.json'))
            self.assertEqual(len(protocols), 1)
            recorded = json.loads(protocols[0].read_text(encoding='utf-8'))
            self.assertEqual(Path(recorded['output']), protocols[0].parent.resolve())
            self.assertIsNone(settings['output'])

    def test_explicit_output_does_not_overwrite_an_existing_suite(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'explicit'
            settings = dict(output=str(output), train_games=[], test_games=[], modes=[])
            run_suite(settings)
            protocol = output / 'suite_protocol.json'
            before = protocol.read_bytes()
            with self.assertRaises(FileExistsError):
                run_suite(settings)
            self.assertEqual(before, protocol.read_bytes())


if __name__ == '__main__':
    unittest.main()
