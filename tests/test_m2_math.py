"""Pure synthetic software tests. Never import or load any biological specimen."""

import itertools
import math
import unittest
from fractions import Fraction as F

from src.m2_math import directional_pair, rank_weights, strict_specificity


def brute(t, h, a, m, k):
    """Directly enumerate the subsets and count controls using strict comparisons."""
    pairs = []
    for subset in itertools.combinations(t, m):
        cutoff = sorted(subset)[k - 1]
        pairs.append(tuple(F(sum(x < cutoff for x in c), len(c)) for c in (h, a)))
    mean = lambda seq: sum(seq) / len(pairs)
    w_min = mean(min(pair) for pair in pairs)
    reversed_order = min(mean(source) for source in zip(*pairs))
    diffs = [hh - aa for hh, aa in pairs]
    gap = (mean(map(abs, diffs)) - abs(mean(diffs))) / 2
    return w_min, reversed_order, gap, min(diffs) < 0 < max(diffs)


def oriented(groups, sign):
    return tuple(tuple(sign * v for v in group) for group in groups)


def scores(groups, m, k):
    both = [directional_pair(*oriented(groups, s), m, k) for s in (1, -1)]
    return tuple(max(values) for values in zip(*both))


class RankIdentities(unittest.TestCase):
    def test_nonnegative_weights_sum_to_one(self):
        for n in range(1, 17):
            for m in range(1, n + 1):
                for k in range(1, m + 1):
                    probabilities = dict(rank_weights(n, m, k))
                    self.assertEqual(set(probabilities), set(range(k, n - m + k + 1)))
                    self.assertTrue(all(w > 0 for w in probabilities.values()))
                    self.assertEqual(sum(probabilities.values()), 1)

    def test_rank_probabilities_match_exhaustive_subsets(self):
        for n in range(1, 10):
            for m in range(1, n + 1):
                subsets = list(itertools.combinations(range(1, n + 1), m))
                for k in range(1, m + 1):
                    observed = [s[k - 1] for s in subsets]
                    truth = {i: F(observed.count(i), len(subsets)) for i in set(observed)}
                    self.assertEqual(dict(rank_weights(n, m, k)), truth)

    def test_nominal_plan_and_boundary_cases(self):
        self.assertEqual(math.comb(29, 20), 10_015_005)
        for k in (2, 3):
            ws = dict(rank_weights(29, 20, k))
            self.assertEqual(list(ws), list(range(k, k + 10)))
            self.assertEqual(sum(ws.values()), 1)
            self.assertEqual(sum(i * w for i, w in ws.items()), F(k * 30, 21))
        self.assertEqual(rank_weights(20, 20, 3), ((3, F(1)),))
        self.assertEqual(list(dict(rank_weights(24, 20, 3))), [3, 4, 5, 6, 7])

    def test_invalid_parameters_fail_closed(self):
        for args in ((19, 20, 3), (4, 2, 3), (4, 2, 0), (4, 0, 0), (3, 3, 2.0), (2, 2, True)):
            with self.assertRaises(ValueError):
                rank_weights(*args)
        for bad in ([], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                directional_pair([1, 2], [0], bad, 1, 1)
        with self.assertRaises(ValueError):
            strict_specificity([0, 1], math.nan)

    def test_calibration_fresh_rank(self):
        # Exchangeable rank calculation, with no biological scores or fitted rule.
        for k in (2, 3):
            correct = 0
            for fresh_rank in range(1, 22):
                old = [r for r in range(1, 22) if r != fresh_rank]
                correct += int(fresh_rank >= old[k - 1])
            self.assertEqual(F(correct, 21), F(21 - k, 21))


class ScoreIdentities(unittest.TestCase):
    def test_strict_ties(self):
        self.assertEqual(strict_specificity([2, 1, 2, 3], 2), F(1, 4))
        self.assertEqual(strict_specificity([1, 1], 1), 0)
        self.assertEqual(strict_specificity([1, 1], 2), 1)
        self.assertEqual(directional_pair([2] * 5, [2] * 3, [2] * 4, 3, 2), (0, 0))
        self.assertEqual(
            directional_pair([3, 2, 2, 1], [1, 2], [0, 2], 2, 2),
            brute([1, 2, 3, 2], [1, 2], [0, 2], 2, 2)[:2],
        )

    def test_common_worse_source_and_identical_controls(self):
        t, h, a = [1, 2, 3, 4, 5], [1, 3, 4], [0, 1, 2]
        for c1, c2 in ((h, a), (a, h), (h, h)):
            for sign in (-1, 1):
                w_min, rev = directional_pair(*oriented((t, c1, c2), sign), 3, 2)
                self.assertEqual(w_min, rev)

    def test_strict_gap_when_harder_control_crosses(self):
        # At threshold 1 the counts are 1/2 vs 0. At 3 they are 1/2 vs 1.
        self.assertEqual(directional_pair([1, 3], [0, 4], [2, 2], 1, 1), (F(1, 4), F(1, 2)))

    def test_exhaustive_score_and_gap_identity_with_ties(self):
        triples = tuple(itertools.combinations_with_replacement(range(3), 3))
        pairs = tuple(itertools.combinations_with_replacement(range(3), 2))
        for groups in itertools.product(triples, pairs, pairs):
            for m in (1, 2, 3):
                for k in range(1, m + 1):
                    w_min, rev = directional_pair(*groups, m, k)
                    exact_min, exact_rev, gap, crossing = brute(*groups, m, k)
                    self.assertEqual((w_min, rev), (exact_min, exact_rev))
                    self.assertEqual(rev - w_min, gap)
                    self.assertGreaterEqual(gap, 0)
                    self.assertEqual(gap > 0, crossing)
                    best_w, best_rev = scores(groups, m, k)
                    self.assertGreaterEqual(best_rev, best_w)

    def test_strictly_monotone_transform_preserves_score_ranks(self):
        panels = [
            ((-2, 0, 2, 4), (1, 1, 2), (3, 1, 0)),
            ((-3, -2, -1, 0), (0, 1, 2), (2, 3, 4)),
            ((4, 4, 5, 6), (0, 1, 2), (2, 3, 4)),
            ((2, 2, 2, 2), (2, 2, 2), (2, 2, 2)),
        ]
        for transform in (lambda x: 7 * x - 4, lambda x: x**3, lambda x: -(x**3)):
            changed = [tuple(tuple(transform(v) for v in g) for g in groups) for groups in panels]
            if transform(-1) < transform(1):
                for old, new in zip(panels, changed):
                    for sign in (1, -1):
                        self.assertEqual(
                            directional_pair(*oriented(old, sign), 2, 1),
                            directional_pair(*oriented(new, sign), 2, 1),
                        )
            for index in (0, 1):
                before = [scores(x, 2, 1)[index] for x in panels]
                after = [scores(x, 2, 1)[index] for x in changed]
                self.assertEqual(before, after)
                self.assertEqual(
                    sorted(range(len(before)), key=before.__getitem__),
                    sorted(range(len(after)), key=after.__getitem__),
                )


if __name__ == "__main__":
    unittest.main()
