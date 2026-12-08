"""Spec tests for whole-library confidence, reconciliation and bounded work."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from replay import replay

ROOT = Path(__file__).resolve().parent
RECONCILE = ROOT / 'fixtures' / 'reconcile.json'
ORDINARY = ROOT / 'fixtures' / 'ordinary.json'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def global_softmax(doc):
    """Reference: score every candidate of the query together, one pass."""
    from math import exp, fsum
    query = tuple(doc['query'])
    scored = []
    for receipt in doc['returns']:
        for candidate in receipt['candidates']:
            score = fsum(q * x for q, x in zip(query, candidate['features']))
            scored.append((receipt['shard'], candidate['id'], score))
    if not scored:
        return None, []
    top = max(score for _, _, score in scored)
    mass = fsum(exp(score - top) for _, _, score in scored)
    confidence = 1.0 / mass
    leaders = sorted((shard, item_id) for shard, item_id, score in scored if score == top)
    return confidence, leaders


def make_doc(expected, returns, threshold=0.5, query=(1, 1)):
    return {
        'query': list(query),
        'threshold': threshold,
        'expected': expected,
        'returns': [
            {
                'shard': shard,
                'candidates': [
                    {'id': item_id, 'features': list(features)}
                    for item_id, features in candidates
                ],
            }
            for shard, candidates in returns
        ],
    }


class ReconcileFixtureTests(unittest.TestCase):
    def setUp(self):
        self.doc = load(RECONCILE)
        self.ref_conf, self.ref_leaders = global_softmax(self.doc)

    def test_global_confidence_matches_all_candidates_together(self):
        receipt = replay(self.doc, 2)
        self.assertAlmostEqual(receipt['confidence'], self.ref_conf, delta=1e-12)
        self.assertEqual(receipt['confidence'], 0.35218742835175143)
        self.assertEqual(self.ref_leaders, [('prints', 'print-834')])

    def test_wrong_shard_local_confidence_would_archive_but_global_reviews(self):
        receipt = replay(self.doc, 2)
        self.assertEqual(receipt['decision'], 'review')
        self.assertEqual(receipt['winner'], {'shard': 'prints', 'id': 'print-834'})
        self.assertEqual(receipt['retry_shards'], [])
        # The print-shard-only confidence was 0.731 >= 0.55; the global one is not.
        self.assertLess(receipt['confidence'], self.doc['threshold'])
        self.assertGreater(0.7310585786300049, self.doc['threshold'])

    def test_counters_and_merge_peak_for_each_batch(self):
        for batch, expected_peak_block in ((1, 1), (2, 2), (3, 3), (8, 4), (16, 4)):
            with self.subTest(batch=batch):
                receipt = replay(self.doc, batch)
                self.assertEqual(receipt['scored_rows'], 7)
                self.assertEqual(receipt['peak_score_rows'], expected_peak_block)
                self.assertEqual(receipt['peak_pending_shards'], 3)

    def test_decision_identity_and_confidence_invariant_to_batch(self):
        first = replay(self.doc, 1)
        for batch in (2, 3, 5, 8, 13):
            receipt = replay(self.doc, batch)
            self.assertEqual(receipt['decision'], first['decision'])
            self.assertEqual(receipt['winner'], first['winner'])
            self.assertEqual(receipt['confidence'], first['confidence'])

    def test_invariant_to_return_and_candidate_order(self):
        import itertools
        import random
        base = replay(self.doc, 4)
        shards = self.doc['returns']
        for case, order in enumerate(itertools.permutations(range(len(shards)))):
            doc = json.loads(json.dumps(self.doc))
            doc['returns'] = [self.doc['returns'][i] for i in order]
            rng = random.Random(case)
            for receipt in doc['returns']:
                rng.shuffle(receipt['candidates'])
            receipt = replay(doc, rng.choice((1, 2, 3, 8)))
            self.assertEqual(receipt['decision'], base['decision'], order)
            self.assertEqual(receipt['winner'], base['winner'], order)
            self.assertLess(abs(receipt['confidence'] - base['confidence']), 1e-12, order)
            self.assertEqual(receipt['scored_rows'], 7)


class DecisionSemanticsTests(unittest.TestCase):
    def test_unique_winner_above_threshold_archives_with_global_confidence(self):
        # Shard a has the global top (score 4); shard b contributes a rival at 2.
        doc = make_doc(
            {'a': 2, 'b': 1},
            [('a', [('a-top', (2, 2)), ('a-low', (1, 0))]),
             ('b', [('b-x', (1, 1))])],
            threshold=0.6,
        )
        ref_conf, leaders = global_softmax(doc)
        self.assertEqual(leaders, [('a', 'a-top')])
        receipt = replay(doc, 2)
        self.assertEqual(receipt['decision'], 'archive')
        self.assertEqual(receipt['winner'], {'shard': 'a', 'id': 'a-top'})
        self.assertAlmostEqual(receipt['confidence'], ref_conf, delta=1e-12)
        self.assertGreaterEqual(receipt['confidence'], 0.6)

    def test_unique_low_confidence_goes_review_but_keeps_winner_visible(self):
        doc = make_doc(
            {'a': 2, 'b': 1},
            [('a', [('a1', (2, 0)), ('a2', (1, 0))]),
             ('b', [('b1', (0, 0))])],
            threshold=0.9,
        )
        receipt = replay(doc, 2)
        self.assertEqual(receipt['decision'], 'review')
        self.assertEqual(receipt['winner'], {'shard': 'a', 'id': 'a1'})
        self.assertIsNotNone(receipt['confidence'])
        self.assertLess(receipt['confidence'], 0.9)
        self.assertAlmostEqual(receipt['confidence'], 1 / (1 + math.exp(-1) + math.exp(-2)),
                               delta=1e-12)

    def test_tied_top_reviews_without_link_but_reports_top_confidence(self):
        doc = make_doc(
            {'a': 1, 'b': 1},
            [('a', [('a1', (10, 0))]), ('b', [('b1', (5, 5))])],
            threshold=0.1,
        )
        receipt = replay(doc, 2)
        self.assertEqual(receipt['decision'], 'review')
        self.assertIsNone(receipt['winner'])
        self.assertAlmostEqual(receipt['confidence'], 0.5, delta=1e-12)
        self.assertEqual(receipt['retry_shards'], [])

    def test_tie_inside_one_shard_is_also_a_tie(self):
        doc = make_doc(
            {'a': 2},
            [('a', [('a2', (0, 1)), ('a1', (1, 0))])],
            threshold=0.1,
        )
        receipt = replay(doc, 1)
        self.assertEqual(receipt['decision'], 'review')
        self.assertIsNone(receipt['winner'])
        self.assertAlmostEqual(receipt['confidence'], 0.5, delta=1e-12)
        self.assertEqual(receipt['scored_rows'], 2)
        self.assertEqual(receipt['peak_score_rows'], 1)

    def test_no_candidates_leaves_link_and_confidence_empty(self):
        doc = make_doc({'a': 0, 'b': 0}, [('a', []), ('b', [])])
        receipt = replay(doc, 2)
        self.assertEqual(receipt['decision'], 'review')
        self.assertIsNone(receipt['winner'])
        self.assertIsNone(receipt['confidence'])
        self.assertEqual(receipt['retry_shards'], [])
        self.assertEqual(receipt['scored_rows'], 0)
        self.assertEqual(receipt['peak_score_rows'], 0)
        self.assertEqual(receipt['peak_pending_shards'], 0)


class ReconciliationTests(unittest.TestCase):
    def test_missing_shard_lists_it_and_empties_outcome(self):
        doc = make_doc({'z': 1, 'a': 1, 'm': 1},
                      [('z', [('z1', (1, 1))]), ('m', [('m1', (1, 1))])])
        receipt = replay(doc, 2)
        self.assertEqual(receipt['decision'], 'review')
        self.assertIsNone(receipt['winner'])
        self.assertIsNone(receipt['confidence'])
        self.assertEqual(receipt['retry_shards'], ['a'])
        self.assertEqual(receipt['scored_rows'], 0)
        self.assertEqual(receipt['peak_pending_shards'], 0)

    def test_count_mismatch_lists_shard(self):
        doc = make_doc({'a': 2}, [('a', [('a1', (1, 1))])])
        self.assertEqual(replay(doc, 2)['retry_shards'], ['a'])

    def test_all_failing_registered_shards_listed_in_plan_order(self):
        doc = make_doc(
            {'zeta': 1, 'alpha': 1, 'mid': 2},
            [('zeta', [('z', (1, 1))]),
             ('mid', [('m1', (1, 1)), ('m2', (1, 1))]),
             # alpha missing; mid count matches
             ],
        )
        receipt = replay(doc, 2)
        self.assertEqual(receipt['retry_shards'], ['alpha'])

        doc = make_doc(
            {'zeta': 1, 'alpha': 1},
            [('zeta', [('z', (1, 1))])],  # alpha missing
        )
        self.assertEqual(replay(doc, 2)['retry_shards'], ['alpha'])

        doc = make_doc(
            {'zeta': 1, 'alpha': 1},
            [('zeta', [('z', (1, 1))]),
             ('alpha', [('a', (1, 1)), ('extra', (1, 1))])],
        )
        receipt = replay(doc, 2)
        self.assertEqual(set(receipt['retry_shards']), {'alpha'})

    def test_conflicting_duplicate_returns_flag_shard(self):
        doc = make_doc(
            {'a': 1},
            [('a', [('a1', (1, 0))]), ('a', [('a1', (2, 0))])],
        )
        receipt = replay(doc, 2)
        self.assertEqual(receipt['retry_shards'], ['a'])
        self.assertIsNone(receipt['winner'])
        self.assertIsNone(receipt['confidence'])

    def test_verbatim_resend_is_same_return_and_scored_once(self):
        returns = [
            ('a', [('a1', (3, 1))]),
            ('b', [('b1', (1, 1))]),
            ('a', [('a1', (3, 1))]),
        ]
        doc = make_doc({'a': 1, 'b': 1}, returns)
        receipt = replay(doc, 1)
        self.assertEqual(receipt['retry_shards'], [])
        self.assertEqual(receipt['scored_rows'], 2)
        self.assertEqual(receipt['peak_score_rows'], 1)
        self.assertEqual(receipt['peak_pending_shards'], 2)
        self.assertEqual(receipt['winner'], {'shard': 'a', 'id': 'a1'})

    def test_equal_content_different_candidate_order_is_same_return(self):
        doc = make_doc(
            {'a': 2},
            [('a', [('a1', (1, 1)), ('a2', (2, 2))]),
             ('a', [('a2', (2, 2)), ('a1', (1, 1))])],
        )
        receipt = replay(doc, 2)
        self.assertEqual(receipt['retry_shards'], [])
        self.assertEqual(receipt['scored_rows'], 2)
        self.assertEqual(receipt['winner'], {'shard': 'a', 'id': 'a2'})
        self.assertAlmostEqual(receipt['confidence'], 1 / (1 + math.exp(-2)), delta=1e-12)


class BoundedMergeTests(unittest.TestCase):
    def test_merge_peak_is_window_high_water_mark(self):
        for shard_count, expected_peak in ((1, 1), (3, 3), (8, 8), (9, 8), (20, 8)):
            expected = {f's{i}': 1 for i in range(shard_count)}
            returns = [(f's{i}', [(f'c{i}', (i, 0))]) for i in range(shard_count)]
            receipt = replay(make_doc(expected, returns, threshold=0.0), 2)
            self.assertEqual(receipt['peak_pending_shards'], expected_peak, shard_count)
            self.assertLessEqual(receipt['peak_pending_shards'], 8)
            self.assertEqual(receipt['scored_rows'], shard_count)

    def test_batch_never_exceeds_capacity_block_size(self):
        doc = make_doc(
            {'big': 5},
            [('big', [(f'c{i}', (i, i)) for i in range(5)])],
        )
        for batch in (1, 2, 4, 8):
            receipt = replay(doc, batch)
            self.assertLessEqual(receipt['peak_score_rows'], batch)
            self.assertEqual(receipt['scored_rows'], 5)


class CliAndIsolationTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.check_output(
            [sys.executable, str(ROOT / 'replay.py'), *args], cwd=ROOT, text=True
        )

    def test_cli_reconcile_matches_api(self):
        out = self.run_cli(str(RECONCILE), '--batch', '2')
        self.assertEqual(json.loads(out), replay(load(RECONCILE), 2))

    def test_ordinary_single_shard_sample_still_archives(self):
        out = self.run_cli(str(ORDINARY), '--batch', '2')
        receipt = json.loads(out)
        expected = replay(load(ORDINARY), 2)
        self.assertEqual(receipt, expected)
        self.assertEqual(receipt['decision'], 'archive')
        self.assertEqual(receipt['winner'], {'shard': 'prints', 'id': 'print-834'})
        self.assertEqual(receipt['peak_pending_shards'], 1)

    def test_multiple_files_in_one_command_keep_separate_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            many = Path(tmp) / 'many.json'
            bad = Path(tmp) / 'bad.json'
            shard_count = 20
            many.write_text(json.dumps(make_doc(
                {f's{i}': 1 for i in range(shard_count)},
                [(f's{i}', [(f'c{i}', (i, 0))]) for i in range(shard_count)],
                threshold=0.0,
            )), encoding='utf-8')
            bad.write_text(json.dumps(make_doc(
                {'x': 1, 'y': 1}, [('x', [('x1', (1, 1))])])), encoding='utf-8')

            out = self.run_cli(str(many), str(ORDINARY), str(RECONCILE), str(bad), '--batch', '2')
            lines = [json.loads(line) for line in out.strip().splitlines()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines[0], replay(load(many), 2))
            self.assertEqual(lines[1], replay(load(ORDINARY), 2))
            self.assertEqual(lines[2], replay(load(RECONCILE), 2))
            self.assertEqual(lines[3], replay(load(bad), 2))
            # Counter state from the 20-shard replay must not leak into ordinary.
            self.assertEqual(lines[0]['peak_pending_shards'], 8)
            self.assertEqual(lines[1]['peak_pending_shards'], 1)
            self.assertEqual(lines[1]['scored_rows'], 2)

    def test_invalid_capacity_raises(self):
        with self.assertRaises(ValueError):
            replay(load(ORDINARY), 0)
        with self.assertRaises(ValueError):
            replay(load(ORDINARY), 1.5)


if __name__ == '__main__':
    unittest.main()
