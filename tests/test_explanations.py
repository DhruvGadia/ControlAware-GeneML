"""Descriptive explanation checks on small, entirely invented records."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256

from src.explanations import compare_panels, explain


def fixtures():
    models, evaluations = [], []
    for fit, genes, coef, rows in [
        ("one", ["a", "b"], [1.0, 1.0], [[2.0, 5.0], [3.0, 1.0]]),
        ("two", ["a", "c"], [-1.0, 0.0], [[2.0, 0.0], [3.0, 0.0]]),
    ]:
        models.append(
            dict(
                fit_id=fit,
                arm="B",
                policy="example",
                genes=genes,
                coef=coef,
                intercept=0.2,
                selection={
                    "signs": [1, 1],
                    "diagnostics": {"boundary_tie_count": 2, "boundary_tie_split": True},
                },
            )
        )
        evaluations.append(
            dict(
                fit_id=fit,
                arm="B",
                policy="example",
                donors=["d", "d"],
                tissue=["A", "T"],
                contributions=rows,
                scores=[sum(r) + 0.2 for r in rows],
            )
        )
    return models, evaluations


class Explanations(unittest.TestCase):
    def test_frequency_hash_majority_and_sign_reversals(self):
        m, e = fixtures()
        report = explain(m, e)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["fits"], 2)
        self.assertEqual(report["genes"]["b"]["frequency"], 0.5)
        self.assertEqual(report["genes"]["a"]["reversals"], 1)
        self.assertEqual(report["genes"]["a"]["coefficient_sign"]["agreement"]["fraction"], 0.0)
        self.assertTrue(report["genes"]["c"]["coefficient_sign"]["indeterminate"])
        self.assertEqual(report["consensus"][0], {"gene": "a", "sign": None})
        tie = min("bc", key=lambda g: sha256(("20261212/" + g).encode()).digest())
        self.assertEqual(report["consensus"][1]["gene"], tie)
        self.assertEqual(report["boundary"]["split_ties"], 2)
        # Changes to evaluation contributions cannot alter the consensus.
        e[0]["contributions"][0] = [-3.0, 10.0]
        self.assertEqual(explain(m, e)["consensus"], report["consensus"])

    def test_zero_fill_by_donor_and_tissue(self):
        m, e = fixtures()
        terms = explain(m, e)["contributions"]
        a, t = terms["donor_tissue"]
        self.assertEqual((a["tissue"], t["tissue"]), ("A", "T"))
        self.assertAlmostEqual(a["logit_terms_sd_norm"], 5 / 2**0.5)
        self.assertAlmostEqual(t["logit_terms_sd_norm"], 1 / 2**0.5)
        self.assertEqual(terms["top_absolute_jaccard"]["A"]["means"], [0.0, 1 / 3])
        self.assertEqual(terms["top_absolute_jaccard"]["T"]["means"], [1.0, 1 / 3])
        one = explain(m[:1], e[:1])["contributions"]
        self.assertIsNone(one["donor_tissue"][0]["max_gene_sd"])
        self.assertFalse(one["top_absolute_jaccard"])

    def test_joint_denominators_and_order(self):
        m, _ = fixtures()
        other = deepcopy(m)
        other[0]["coef"][0] = -1.0
        other[1]["genes"][0] = "e"
        summary = compare_panels(m, other[::-1])
        json.dumps(summary, allow_nan=False)
        self.assertAlmostEqual(summary["mean_jaccard"], 2 / 3)
        self.assertEqual(
            summary["coefficient_sign"],
            dict(agreed=1, defined_pairs=2, joint_pairs=3, undefined_pairs=1, fraction=0.5),
        )
        self.assertEqual(summary["selection_direction"]["agreed"], 3)
        self.assertEqual(summary["identical_panels"], 1)

    def test_reject_misalignment_and_invalid_terms(self):
        m, e = fixtures()
        with self.assertRaises(ValueError):
            compare_panels(m, m[:1])
        with self.assertRaises(ValueError):
            explain(m, e[::-1])
        with self.assertRaises(ValueError):
            explain(m, e[:1])
        with self.assertRaises(ValueError):
            explain(m + m, e + e)
        e[0]["scores"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            explain(m, e)

    def test_evaluation_must_name_the_fit_arm_and_policy(self):
        for key in ("fit_id", "arm", "policy"):
            with self.subTest(key=key):
                m, e = fixtures()
                del e[0][key]
                with self.assertRaisesRegex(ValueError, key):
                    explain(m, e)
                e[0][key] = "other"
                with self.assertRaisesRegex(ValueError, key):
                    explain(m, e)


if __name__ == "__main__":
    unittest.main()
