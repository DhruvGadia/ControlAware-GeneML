"""Synthetic numerical tests of calibration, paired evaluation and uncertainty."""

import hashlib
import json
import unittest

import numpy as np

from src.metrics import (
    aggregate,
    calibrate,
    contrast,
    discrimination_summary,
    evaluate,
    stability,
)


def block(fit, patients, tumors, margins, healthy, controls):
    """Create paired specimen calls, never biological observations."""
    return [
        {"fit_id": fit, "donor_id": d, "tissue": group, "call": call}
        for group, people, calls in (
            ("T", patients, tumors),
            ("A", patients, margins),
            ("H", healthy, controls),
        )
        for d, call in zip(people, calls, strict=True)
    ]


def keys(n):
    return tuple(hashlib.sha256(f"synthetic-{i}".encode()).hexdigest() for i in range(n))


class CalibrationAndScores(unittest.TestCase):
    def test_calibration_rank_ties_and_guard(self):
        scores = np.arange(20, dtype=float)[::-1]
        self.assertEqual(calibrate(scores), 2)
        self.assertEqual(calibrate(scores, 2), 1)
        self.assertEqual(calibrate([5.0] * 20), 5.0)
        self.assertTrue(np.array_equal(scores, np.arange(20)[::-1]))
        for invalid in (
            [],
            scores[:19],
            np.r_[scores, 0],
            scores[:, None],
            np.r_[scores[:19], np.inf],
            np.r_[scores[:19], np.nan],
        ):
            with self.assertRaises(ValueError):
                calibrate(invalid)
        for k in (1, 4, 3.2):
            with self.assertRaises(ValueError):
                calibrate(scores, k)

    def test_ties_pair_exclusion_precision_and_partial_area(self):
        scores = [3.0, 1.0, 2.0, 1.0, 0.0, 1.0]
        people = ["p0", "p1", "p0", "p1", "h0", "h1"]
        report = evaluate(scores, "TTAAHH", people, 1.0)
        self.assertEqual(report["calls"], [1, 1, 1, 1, 0, 1])
        self.assertEqual(report["threshold_ties"], {"T": 1, "A": 1, "H": 1})
        self.assertEqual(report["specificity"], {"H": 0.5, "A": 0.0})
        self.assertEqual(report["sensitivity"], 1.0)
        a = report["discrimination"]["A"]
        self.assertEqual(a["auc"], 0.625)
        # Cross-person pairs are 3 versus 1 (win) and 1 versus 2 (loss).
        self.assertEqual(a["auc_unpaired"], 0.5)
        self.assertEqual((a["pairs"], a["pairs_unpaired"]), (4, 2))
        self.assertEqual(a["ap"], 0.75)
        self.assertAlmostEqual(a["pauc"], 0.1)
        self.assertEqual(report["discrimination"]["H"]["auc"], 0.875)
        # Interleaved people, strictly increasing transformation, shifted cutoff.
        order = [3, 0, 1, 5, 2, 4]
        other = evaluate(
            (np.asarray(scores)[order] + 1) ** 3,
            np.array(list("TTAAHH"))[order],
            np.array(people)[order],
            8.0,
        )
        self.assertEqual(report["discrimination"], other["discrimination"])
        self.assertEqual(report["specificity"], other["specificity"])

    def test_threshold_equality_and_degenerate_auc(self):
        tied = evaluate([1.0, 1.0, 1.0], "TAH", ["p", "p", "h"], 1.0)
        self.assertEqual(tied["specificity"], {"A": 0.0, "H": 0.0})
        spec = tied["discrimination"]["A"]
        self.assertIsNone(spec["auc_unpaired"])
        self.assertEqual(spec["auc"], 0.5)
        self.assertEqual(spec["ap"], 0.5)
        self.assertAlmostEqual(spec["pauc"], 0.05)
        high = np.nextafter(1.0, np.inf)
        out = evaluate([1.0, 1.0, 1.0], "TAH", ["p", "p", "h"], high)
        self.assertEqual(out["calls"], [0, 0, 0])
        self.assertEqual(tied["discrimination"], out["discrimination"])
        json.dumps(tied, allow_nan=False)

    def test_fold_weighting_never_pools_logits(self):
        first = evaluate([1.0, 1.0, 1.0], "TAH", ["p", "p", "h"], 1.0)
        second = evaluate([5.0, 4.0, 0.0, 1.0, 2.0], "TTAAH", ["a", "b", "a", "b", "h"], 3.0)
        report = discrimination_summary([first, second])
        self.assertAlmostEqual(report["A"]["auc"]["weighted_mean"], (4 + 0.5) / 5)
        self.assertEqual(report["A"]["auc_unpaired"]["weighted_mean"], 1.0)
        self.assertAlmostEqual(report["A"]["pauc"]["weighted_mean"], (2 + 0.05) / 3)
        self.assertAlmostEqual(report["A"]["ap"]["weighted_mean"], (2 + 0.5) / 3)
        self.assertEqual(report["H"]["prevalence_by_fold"], [0.5, 2 / 3])
        json.dumps(report, allow_nan=False)

    def test_reject_bad_test_specimens(self):
        for tissue, donors in (
            ("TAH", ["p", "p", "p"]),
            ("TAH", ["p", "q", "h"]),
            ("TTH", ["p", "p", "h"]),
            ("TAH", ["p", "p", ""]),
        ):
            with self.assertRaises(ValueError):
                evaluate([0.0, 0.0, 1.0], tissue, donors, 0.5)
        with self.assertRaises(ValueError):
            evaluate([0.0, 0.0, np.nan], "TAH", ["p", "p", "h"], 0.5)
        with self.assertRaises(ValueError):
            evaluate([0.0, 1.0, 0.0], "TAH", ["p", "p", "h"], np.inf)


class PairedInference(unittest.TestCase):
    def setUp(self):
        self.one = block("r01_f01_d1", ["p"], [1], [0], ["h"], [1])
        self.two = block("r01_f02_d1", ["q"], [0], [1], ["k"], [0])

    def test_minimum_after_donor_means(self):
        policy = aggregate(self.one + self.two)
        self.assertEqual(policy["worst_specificity"], 0.5)
        self.assertEqual(policy["mean_fit_minimum"], 0.0)
        self.assertEqual(policy["mean_pass_minimum"], 0.5)
        self.assertEqual(policy["limiting_source"], "tie")
        repeated = block("r02_f01_d1", ["p"], [1], [1], ["h"], [1])
        partial = aggregate(self.one + self.two + repeated)
        self.assertEqual(partial["sensitivity"], 0.5)
        self.assertEqual(partial["specificity"]["A"], 0.25)
        self.assertEqual(partial["test_appearances"], [1, 2])
        self.assertFalse(partial["all_passes_cover_observed_donors_once"])

    def test_contrast_direction_and_limiting_source(self):
        left = block("r01_f01_d1", ["p", "q"], [1, 0], [1, 1], ["h", "k"], [0, 0])
        right = block("r01_f01_d1", ["p", "q"], [1, 1], [1, 0], ["h", "k"], [1, 1])
        result = contrast(left, right, "A")
        self.assertEqual(result["delta"], 0.5)
        self.assertEqual(result["discordance"]["A"], {"left_only": 0.5, "right_only": 0.0})
        other = contrast(left, list(reversed(right)), "B")
        self.assertEqual(other["delta"], 0.0)
        self.assertEqual(other["limiting_source_switches"], 1)
        self.assertEqual(other["sensitivity_change"], -0.5)
        self.assertAlmostEqual(other["specificity_change"]["H"], 1.0)
        self.assertTrue(other["margin_checks"]["point_loss_over_5pp"]["A"])

    def test_reproducible_joint_bootstrap_and_source_bound(self):
        a = self.one + self.two
        b = [dict(r, call=1 - r["call"]) for r in a]
        seed_list = keys(63)
        primary = contrast(a, b, "A", seed_list)
        self.assertEqual(primary, contrast(a[::-1], b, "A", seed_list))
        # T and A calls are complementary within each patient. Thus the
        # sensitivity and margin-FPR *differences* have opposite signs.
        draws = []
        for seed in seed_list:
            s = int(hashlib.sha256((seed + "/patient").encode()).hexdigest(), 16)
            pt = np.random.Generator(np.random.PCG64(s)).integers(2, size=2)
            draws.append(2 * pt.mean() - 1)
        np.testing.assert_allclose(
            primary["bootstrap"]["delta_interval"], np.quantile(draws, [0.025, 0.975])
        )
        np.testing.assert_allclose(
            primary["bootstrap"]["sensitivity_interval"],
            np.quantile(-np.asarray(draws), [0.025, 0.975]),
        )
        main = contrast(a, b, "B", seed_list)
        interval = main["bootstrap"]
        limits = interval["marginal_specificity_intervals"]
        expected = [
            min(v[i] for v in limits["left"].values())
            - min(v[1 - i] for v in limits["right"].values())
            for i in (0, 1)
        ]
        self.assertEqual(interval["source_bound"], expected)
        self.assertEqual(interval["replicates"], len(seed_list))
        self.assertEqual(main, contrast(a[::-1], b[::-1], "B", seed_list))
        json.dumps(main, allow_nan=False)

    def test_identical_policies_do_not_gain_uncertainty_from_repeated_calls(self):
        policy = self.one + self.two
        res = contrast(policy, policy, "B", keys(31))
        self.assertEqual(res["bootstrap"]["delta_interval_pp"], [0.0, 0.0])
        self.assertIn("delta", res["bootstrap"]["degenerate_statistics"])
        self.assertFalse(res["margin_checks"]["point_gain_at_least_5pp"])

    def test_exact_five_point_boundaries_and_scale_illustration(self):
        patients = [f"p{i}" for i in range(20)]
        healthy = [f"h{i}" for i in range(20)]
        none, one = [0] * 20, [1] + [0] * 19
        a = block("r01_f01_d1", patients, [1] * 20, none, healthy, none)
        b = block("r01_f01_d1", patients, [1] * 20, one, healthy, none)
        result = contrast(a, b, "B")
        self.assertTrue(result["margin_checks"]["point_gain_at_least_5pp"])
        boundary = contrast(b, a, "B")
        self.assertFalse(boundary["margin_checks"]["point_loss_over_5pp"]["A"])
        one_pass = result["left"]["by_pass"]["r01_d1"]
        limits = one_pass["illustrative_independent_error_limits_95"]["T"]
        self.assertEqual(limits[0], 0.0)
        self.assertAlmostEqual(limits[1], 1 - 0.025 ** (1 / 20))

    def test_reject_inconsistent_support(self):
        with self.assertRaises(ValueError):
            contrast(self.one + self.two, self.one, "A")
        with self.assertRaises(ValueError):
            contrast(self.one, self.one, "A", ["key", "key"])
        with self.assertRaises(ValueError):
            contrast(self.one, self.one, "C")
        with self.assertRaises(ValueError):
            aggregate(self.one + [self.one[0]])
        with self.assertRaises(ValueError):
            aggregate(self.one[1:])

    def test_reject_duplicate_people_within_pass_but_allow_new_draw(self):
        for patient, healthy in (("p", "k"), ("q", "h")):
            duplicate = block("r01_f02_d1", [patient], [0], [1], [healthy], [1])
            with self.subTest(patient=patient, healthy=healthy):
                with self.assertRaisesRegex(ValueError, "across folds"):
                    aggregate(self.one + duplicate)
                with self.assertRaisesRegex(ValueError, "across folds"):
                    contrast(self.one + duplicate, self.one + duplicate, "B")
        next_draw = [dict(row, fit_id="r01_f02_d2") for row in self.one]
        self.assertEqual(aggregate(self.one + next_draw)["test_appearances"], [2, 2])

    def test_stability_chance_correction(self):
        same = stability([["a", "b"], ["b", "a"]], 4)
        self.assertEqual(same["chance_adjusted"], 1.0)
        different = stability([["a", "b"], ["b", "c"]], 4)
        self.assertAlmostEqual(different["mean_jaccard"], 1 / 3)
        self.assertEqual(different["chance_adjusted"], 0.0)
        self.assertIsNone(stability([["a", "b"], ["b"]], 4)["chance_adjusted"])
        self.assertIsNone(stability([["a"]], 4)["mean_jaccard"])
        self.assertIsNone(stability([["a"], ["a"]], 1)["chance_adjusted"])
        with self.assertRaises(ValueError):
            stability([["a", "a"]], 4)


if __name__ == "__main__":
    unittest.main()
