import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from intake import read_frames
from replay import replay
from scoring import Work, score_shard


ROOT = Path(__file__).resolve().parent
ORDINARY = ROOT / 'fixtures' / 'ordinary.json'


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(ORDINARY.read_text())

    def test_intake_retains_catalogue_identity_and_features(self):
        query, threshold, plan, frames = read_frames(self.doc)
        self.assertEqual(query, (1, 1))
        self.assertEqual(threshold, 0.8)
        self.assertEqual(plan, {'prints': 2})
        self.assertEqual(frames[0].rows['print-834'], (2, 1))

    def test_actual_scoring_at_capacity_one(self):
        query, _, _, frames = read_frames(self.doc)
        work = Work()
        summary = score_shard(query, frames[0], 1, work)
        self.assertEqual(summary.score, 3)
        self.assertAlmostEqual(summary.confidence, 1 / (1 + math.exp(-3)))
        self.assertEqual(work, Work(scored_rows=2, peak_score_rows=1))

    def test_api_and_cli_produce_same_archive_decision(self):
        result = subprocess.check_output([sys.executable, 'replay.py', str(ORDINARY),
                                          '--batch', '2'], cwd=ROOT, text=True)
        expected = replay(self.doc, 2)
        self.assertEqual(json.loads(result), expected)
        self.assertEqual(expected['winner'], {'shard': 'prints', 'id': 'print-834'})
        self.assertEqual(expected['decision'], 'archive')


if __name__ == '__main__':
    unittest.main()
