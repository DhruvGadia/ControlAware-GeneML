"""Synthetic numerical tests only. No biological inputs or patient identifiers."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from src import learner


def fixture(p=11):
    t = np.repeat(["T", "A", "H"], [10, 7, 5])
    z = np.random.default_rng(81).normal(size=(len(t), p))
    z[:, 0] += np.where(t == "T", 1.0, -0.1)
    return (z - z.mean(axis=0)) / z.std(axis=0, ddof=1), t


def objective(z, t, beta, intercept):
    """Direct computation from separate group averages, independent of solver."""
    logits = z @ beta + intercept
    loss_t = np.logaddexp(0.0, -logits[t == "T"]).mean()
    loss_h = np.logaddexp(0.0, logits[t == "H"]).mean()
    loss_a = np.logaddexp(0.0, logits[t == "A"]).mean()
    return 0.5 * loss_t + 0.25 * (loss_a + loss_h) + 0.05 * sum(beta**2)


class RidgeTests(unittest.TestCase):
    def test_group_weights_gradient_and_penalty_on_both_axes(self):
        for p, solver in [(6, "newton"), (75, "woodbury-newton")]:
            with self.subTest(p=p):
                z, t = fixture(p)
                r = learner.fit_ridge(z, t)
                b, c = r["coef"], r["intercept"]
                report = r["diagnostics"]
                json.dumps(report, allow_nan=False)
                self.assertEqual(report["solver"], solver)
                self.assertEqual(report["group_weights"], {"T": 0.5, "H": 0.25, "A": 0.25})
                self.assertLess(report["max_abs_gradient"], 1e-6)
                self.assertAlmostEqual(report["objective"], objective(z, t, b, c))
                self.assertAlmostEqual(report["penalty"], 0.05 * sum(b**2))
                # Finite differences include the intercept. The slightest
                # unplanned penalty on it changes this stationary condition.
                eps = 1e-5
                for d in np.eye(p + 1) * eps:
                    plus = objective(z, t, b + d[:-1], c + d[-1])
                    minus = objective(z, t, b - d[:-1], c - d[-1])
                    self.assertLess(abs((plus - minus) / (2 * eps)), 1e-7)

    def test_two_group_separable_scalar_equation(self):
        for control in ["A", "H"]:
            t = np.array(["T", "T", control])
            r = learner.fit_ridge([[1.0], [1.0], [-1.0]], t)
            b = r["coef"][0]
            self.assertAlmostEqual(r["intercept"], 0.0)
            self.assertAlmostEqual(0.1 * b, 1 / (1 + np.exp(b)), places=8)
            self.assertEqual(r["diagnostics"]["group_weights"], {control: 0.5, "T": 0.5})

    def test_duplicate_rows_within_one_source_preserve_group_total(self):
        # Features passed to the learner are held fixed in this unit test.
        z, t = fixture()
        append = np.r_[np.arange(len(t)), np.flatnonzero(t == "H")]
        a = learner.fit_ridge(z, t)
        b = learner.fit_ridge(z[append], t[append])
        np.testing.assert_allclose(a["coef"], b["coef"], atol=1e-8)
        self.assertAlmostEqual(a["intercept"], b["intercept"], places=8)

    def test_collinear_high_dimension_and_determinism(self):
        z, t = fixture(3)
        matrix = np.tile(z, (1, 97))
        r = learner.fit_ridge(matrix, t)
        s = learner.fit_ridge(matrix, t)
        np.testing.assert_array_equal(r["coef"], s["coef"])
        self.assertEqual(r["intercept"], s["intercept"])
        copies = r["coef"].reshape(-1, 3)
        np.testing.assert_allclose(copies, np.broadcast_to(copies[0], copies.shape), atol=1e-10)
        self.assertLess(r["diagnostics"]["max_abs_gradient"], 1e-6)

    def test_stable_extreme_margin_arithmetic(self):
        with np.errstate(over="raise", invalid="raise"):
            loss, grad, hess = learner._logistic(
                np.array([10000.0, -10000.0, 10000.0, -10000.0]),
                np.array([1.0, 1.0, -1.0, -1.0]),
                np.full(4, 0.25),
            )
        self.assertEqual(loss, 5000.0)
        np.testing.assert_array_equal(grad, [0.0, -0.25, 0.25, 0.0])
        np.testing.assert_array_equal(hess, np.zeros(4))

    def test_invalid_rows_and_failed_optimization_are_explicit(self):
        for fn in (learner.fit_ridge, learner.elastic_entry):
            for z, t in [
                ([[0.0], [np.inf]], ["T", "A"]),
                ([[np.nan], [2.0]], ["H", "T"]),
                ([[0.0], [1.0]], ["A", "H"]),
                ([[0.0], [1.0]], ["T", "T"]),
                ([[0.0], [1.0]], ["T", "C"]),
                ([[0.0], [1.0]], ["T"]),
                ([0.0, 1.0], ["H", "T"]),
                ([[], []], ["T", "A"]),
                ([[1j], [0.0]], ["T", "A"]),
            ]:
                with self.assertRaises(ValueError):
                    fn(z, t)
        with patch.object(learner, "_NEWTON_STEPS", 0), self.assertRaises(RuntimeError):
            learner.fit_ridge(*fixture())
        with patch.object(learner, "_PROX_STEPS", 0), self.assertRaises(RuntimeError):
            learner.elastic_entry(*fixture())


class ElasticTests(unittest.TestCase):
    def test_full_path_and_global_stationarity(self):
        z, t = fixture(5)
        r = learner.elastic_entry(z, t, k=10)
        d = r["diagnostics"]
        json.dumps(d, allow_nan=False)
        self.assertFalse(d["feasible"])
        self.assertEqual(d["status"], "insufficient_entrants")
        path = d["path"]
        self.assertEqual(len(path), 100)
        self.assertEqual(path[0]["nonzero"], 0)
        self.assertTrue(all(step["max_kkt"] < 1e-6 for step in path))
        self.assertEqual(path[-1]["cumulative_entrants"], np.isfinite(r["scores"]).sum())
        zero_grad = -0.25 * z[t == "T"].mean(axis=0) + 0.125 * (
            z[t == "H"].mean(axis=0) + z[t == "A"].mean(axis=0)
        )
        high = np.abs(zero_grad).max() / 0.5
        np.testing.assert_allclose(
            [p["lambda"] for p in path], np.geomspace(high, high * 0.001, 100)
        )

    def test_exact_ties_and_path_entry_equation(self):
        # Two opposite features have equal absolute coefficients. Both
        # enter on step 1 after the intercept-only step even when k=1.
        z = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
        t = ["T", "A", "H"]
        r = learner.elastic_entry(z, t, k=1)
        self.assertTrue(r["diagnostics"]["feasible"])
        np.testing.assert_array_equal(r["scores"], [99.0, 99.0, -np.inf])
        np.testing.assert_array_equal(r["entry_signs"], [1, -1, 0])
        step = r["diagnostics"]["path"][-1]
        # Recover the positive coefficient from the scalar average loss.
        b = -0.5 * np.log(np.expm1(step["weighted_loss"]))
        lam = step["lambda"]
        self.assertAlmostEqual(1.0 / (1.0 + np.exp(2 * b)), 0.5 * lam * (1.0 + b), places=8)
        self.assertAlmostEqual(step["objective"], step["weighted_loss"] + lam * (b + 0.5 * b**2))

    def test_zero_signal_infeasible_and_invalid_k(self):
        z, t = np.zeros((4, 2)), ["H", "A", "T", "T"]
        r = learner.elastic_entry(z, t, k=2)
        self.assertFalse(r["diagnostics"]["feasible"])
        self.assertEqual(r["diagnostics"]["status"], "zero_lambda_max")
        self.assertTrue(np.isneginf(r["scores"]).all())
        for k in [False, 0, 1.1]:
            with self.assertRaises(ValueError):
                learner.elastic_entry(z, t, k=k)

    def test_invariance_to_row_and_feature_order(self):
        z, t = fixture(100)
        a = learner.elastic_entry(z, t)
        b = learner.elastic_entry(z[::-1, ::-1], t[::-1])
        self.assertTrue(a["diagnostics"]["feasible"])
        np.testing.assert_array_equal(a["scores"], b["scores"][::-1])
        np.testing.assert_array_equal(a["entry_signs"], b["entry_signs"][::-1])


if __name__ == "__main__":
    unittest.main()
