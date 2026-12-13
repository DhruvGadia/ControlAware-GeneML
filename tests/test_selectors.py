"""Unit tests for fitting-only selectors on invented numerical fixtures."""

import json
import unittest
from fractions import Fraction
from hashlib import sha256
from itertools import combinations

import numpy as np

from src import m2
from src.m2_math import directional_pair
from src.selectors import RANK_RULES, STABILITY, Infeasible, ranked, select


def exhaustive(t, h, a, size, k):
    fractions = []
    for subset in combinations(t, size):
        cut = sorted(subset)[k - 1]
        fractions.append(
            [
                Fraction(sum(int(value < cut) for value in controls), len(controls))
                for controls in (h, a)
            ]
        )
    n = len(fractions)
    inside = sum(map(min, fractions)) / n
    outside = min(sum(col) for col in zip(*fractions)) / n
    pooled = sum(map(sum, fractions)) / (2 * n)
    return tuple(map(float, (inside, outside, pooled)))


class M2Matrix(unittest.TestCase):
    def test_mean_tie_and_nonzero_ulp_keep_distinct_signs(self):
        # Repeating identical rows in the pooled controls can shift a
        # floating-point mean by one ulp even when the true mean is identical.
        t = np.random.default_rng(4).uniform(0, 100, (29, 1))
        equal = m2.score(t, t.copy(), t.copy())
        for rule in ("m2", "reversed", "pooled"):
            self.assertEqual(equal.best(rule)[1].tolist(), [1])
        # T and H have a genuine sub-roundoff mean difference. Do not
        # convert the fallback's roundoff guard into a near-zero tolerance.
        h = t.copy()
        h[0, 0] = np.nextafter(t[0, 0], np.inf)
        delta, _ = m2.mean_contrasts(t, h)
        self.assertEqual(delta[0, 0], -(h[0, 0] - t[0, 0]) / 29)
        self.assertEqual(m2.score(t, h, t).tie_sign.tolist(), [-1])

    def test_enumeration_including_ties_in_both_directions(self):
        rng = np.random.default_rng(83)
        t, h, a = (rng.integers(-2, 3, size=(n, 9)) for n in (6, 3, 5))
        for m in range(1, 7):
            for k in range(1, m + 1):
                s = m2.score(t, h, a, calibration_size=m, cutoff_rank=k)
                np.testing.assert_allclose(s.weights.sum(axis=1), 1)
                for d, u in enumerate((1, -1)):
                    for j in range(9):
                        truth = exhaustive(u * t[:, j], u * h[:, j], u * a[:, j], m, k)
                        self.assertEqual((s.m2[d, j], s.reversed[d, j], s.pooled[d, j]), truth)

    def test_full_and_perturbed_support_and_integer_reference(self):
        rng = np.random.default_rng(921)
        for n in (20, 24, 29):
            t, h, a = (rng.integers(-3, 4, size=(i, 7)) for i in (n, 14, 15))
            for k in (2, 3):
                s = m2.score(t, h, a, cutoff_rank=k)
                np.testing.assert_array_equal(s.ranks, np.arange(k, n - 20 + k + 1))
                self.assertTrue(np.all(s.reversed >= s.m2))
                for d, u in enumerate((1, -1)):
                    for j in range(7):
                        truth = directional_pair(u * t[:, j], u * h[:, j], u * a[:, j], 20, k)
                        self.assertEqual((s.m2[d, j], s.reversed[d, j]), tuple(map(float, truth)))
                if n == 20:
                    np.testing.assert_array_equal(s.m2, s.reversed)

    def test_crossing_gap_and_always_worse_equivalence(self):
        t = np.array([[1], [3]])
        h, a = np.array([[0], [4]]), np.array([[2], [2]])
        s = m2.score(t, h, a, calibration_size=1, cutoff_rank=1)
        self.assertEqual(s.reversed[0, 0] - s.m2[0, 0], 0.25)
        self.assertTrue(s.audit(0, t, h, a)["1"]["crossing"])
        b = m2.score(t, h, h + 1, calibration_size=1, cutoff_rank=1)
        np.testing.assert_equal(b.m2, b.reversed)

    def test_tied_uniform_tail_and_single_cutoff(self):
        t = np.arange(20)[:, None].astype(float)
        t[2:5] = 2
        h, a = np.array([[0], [2]]), np.array([[-1], [1]])
        tail = m2.score(t, h, a, weighting="tail")
        self.assertEqual((tail.weights[0, :, 0] > 0).sum(), 5)
        # A tie at the threshold is a positive call even for a control.
        single = m2.score(t, h, a, weighting="single")
        self.assertEqual(single.ranks.tolist(), [3])
        self.assertEqual(single.h[0, 0, 0], 0.5)
        self.assertEqual(single.m2[0, 0], 0.5)

    def test_large_binomial_coefficients_do_not_overflow(self):
        t = np.arange(100)[:, None]
        h, a = t[::5], t[::8]
        s = m2.score(t, h, a, calibration_size=50, cutoff_rank=15)
        exact = directional_pair(t[:, 0], h[:, 0], a[:, 0], 50, 15)
        self.assertEqual((s.m2[0, 0], s.reversed[0, 0]), tuple(map(float, exact)))

    def test_reject_invalid_input(self):
        y = np.ones((20, 2))
        for bad in (y[0], y[:, :1], y[:0], y * np.nan):
            with self.assertRaises(ValueError):
                m2.score(y, y, bad)
        with self.assertRaises(ValueError):
            m2.score(y[:19], y, y)


class Selection(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(71).integers(-10, 11, size=(87, 61)).astype(float)
        self.labels = np.repeat(list("THA"), 29)
        self.genes = tuple(f"toy_{j}" for j in range(61))

    def test_baselines_and_orientation_invariance(self):
        for method in (*RANK_RULES, "min_auc"):
            a = select(method, self.x, self.labels, self.genes)
            self.assertEqual(len(set(a["indices"])), 10)
            json.dumps(a, allow_nan=False)
            for values in (self.x**3, -(self.x**3)):
                b = select(method, values, self.labels, self.genes)
                self.assertEqual(a["scores"], b["scores"])
                self.assertEqual(a["indices"], b["indices"])
            if method in RANK_RULES:
                for by_sign in a["diagnostics"]["curves"].values():
                    for d in ("1", "-1"):
                        self.assertGreaterEqual(by_sign[d]["directional_gap"], 0)

    def test_min_auc_half_credit_is_distinct_from_strict(self):
        y = np.repeat(list("THA"), 2)
        x = np.array([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]])
        auc = select("min_auc", x, y, ("a", "b"), k=2)
        strict = select("uniform_all_rev", x, y, ("a", "b"), k=2)
        self.assertEqual(auc["scores"], [0.75, 0.75])
        self.assertEqual(strict["scores"], [0.5, 0.5])
        self.assertEqual(dict(zip(auc["indices"], auc["signs"])), {0: 1, 1: -1})

    def test_gene_rounding_ties_and_hash_order(self):
        eps = 1e-14
        scores = np.ones(61)
        scores[:5] += eps
        for seed in ("20261212", "20261215"):
            expected = sorted(
                range(61), key=lambda j: sha256(f"{seed}/{self.genes[j]}".encode()).digest()
            )[:10]
            self.assertEqual(ranked(scores, self.genes, 10, seed), expected)
            constant_direction = (self.labels == "T").astype(float)
            x = np.tile(constant_direction[:, None], (1, 61))
            out = select("m2", x, self.labels, self.genes, seed=seed)
            self.assertEqual(out["indices"], expected)
            self.assertEqual(out["diagnostics"]["boundary_tie_count"], 61)
            self.assertTrue(out["diagnostics"]["boundary_tie_split"])

    def test_fixed_random_key_ignores_row_values_and_column_order(self):
        key = "fixture-key"
        expected = sorted(self.genes, key=lambda g: sha256(f"{key}/{g}".encode()).digest())[:10]
        for x, names in ((self.x, self.genes), (-self.x[:, ::-1], self.genes[::-1])):
            result = select("random", x, self.labels, names, random_seed=key)
            self.assertEqual([names[j] for j in result["indices"]], expected)
        with self.assertRaises(ValueError):
            select("random", self.x, self.labels, self.genes)

    def test_two_class_and_three_group_effect_scales(self):
        x = np.array([[5], [7], [0], [2], [3], [5]], dtype=float)
        y = np.repeat(list("THA"), 2)
        simple = select("pooled", x[:4], y[:4], ("g",), k=1)
        pooled = select("pooled", x, y, ("g",), k=1)
        signed = select("signed_min", x, y, ("g",), k=1)
        self.assertAlmostEqual(simple["scores"][0], 5 / np.sqrt(2))
        self.assertAlmostEqual(pooled["scores"][0], 3.5 / np.sqrt(15 / 4))
        self.assertAlmostEqual(signed["scores"][0], 2 / np.sqrt(2))
        self.assertEqual(select("gradient", x, y, ("g",), k=1)["indices"], [0])
        with self.assertRaises(Infeasible):
            select("gradient", -x, y, ("g",), k=1)
        with self.assertRaises(Infeasible):
            select("m2", x, y, ("g",), k=1)

    def test_stability_joint_votes_marginal_votes_and_unavailable(self):
        # Gene 0 has support from H and A on different draws. Gene 1 has both
        # on every draw. Gene 2 disappears, then is constant within a draw.
        y = np.repeat(list("THA"), 2)
        first = np.repeat([[1, 0], [0, 1], [1, 1]], 2, axis=0)
        second = np.repeat([[0, 0, 1], [1, 0, 1], [1, 0, 0]], 2, axis=0)
        draws = [(first, y, [0, 1]), (second, y, [1, 2, 0])]
        out = {}
        for method in STABILITY:
            s = select(method, self.x[:, :3], self.labels, self.genes[:3], k=3, draws=draws)
            out[method] = dict(zip(s["indices"], s["scores"]))
            json.dumps(s, allow_nan=False)
            if method == "m1":
                self.assertEqual(s["diagnostics"]["draws"], 2)
                self.assertEqual(set(s["diagnostics"]["zero_vote_fills"]), {"toy_0", "toy_2"})
        self.assertEqual(out["m1"], {0: 0, 1: 1, 2: 0})
        self.assertEqual(out["stability_min"], {0: 0.5, 1: 1, 2: 0})
        self.assertEqual(out["stability_pool"], {0: 1, 1: 1, 2: 0})

    def test_unequal_group_counts_cannot_create_a_signed_vote(self):
        # T and H have exactly equal values, but A has nonzero within-group
        # spread. A positive vote in T-H would create false joint support.
        y = np.repeat(["T", "H", "A"], [20, 10, 10])
        x = np.r_[np.full(30, 0.1), np.arange(10) * 0.01][:, None]
        for method in ("m1", "stability_min"):
            s = select(method, x, y, ["toy"], k=1, draws=[(x, y, [0])])
            self.assertEqual(s["scores"], [0.0])
            self.assertEqual(s["diagnostics"]["votes"]["H"], [[0, 0]])
        y = np.repeat(["T", "H", "A"], [29, 15, 14])
        x = np.where(y == "H", 0.05, 0.1)[:, None]
        with self.assertRaises(Infeasible):
            select("gradient", x, y, ["toy"], k=1)

    def test_fixed_intersection_top_50_and_hard_infeasibility(self):
        x = np.tile((self.labels == "T")[:, None], (1, 61)).astype(float)
        out = select("intersection", x, self.labels, self.genes)
        self.assertEqual(out["diagnostics"]["n_candidates"], 50)
        self.assertEqual(out["diagnostics"]["zero_within_scale_count"], 61)
        x[self.labels == "A"] = 2
        with self.assertRaises(Infeasible):
            select("intersection", x, self.labels, self.genes)

    def test_invalid_draw_mappings_and_gene_columns(self):
        with self.assertRaises(ValueError):
            select("m1", self.x, self.labels, self.genes, draws=[(self.x, self.labels, [0] * 61)])
        with self.assertRaises(ValueError):
            select("m1", self.x, self.labels, self.genes)
        with self.assertRaises(ValueError):
            select("pooled", self.x, self.labels, ("same",) * 61)
        with self.assertRaises(Infeasible):
            select("pooled", self.x, self.labels, self.genes, k=62)


if __name__ == "__main__":
    unittest.main()
