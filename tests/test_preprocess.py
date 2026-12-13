"""Synthetic checks of fitted transformations and column alignment."""

import unittest

import numpy as np
import pandas as pd

from src import preprocess as p


class Preprocessing(unittest.TestCase):
    def test_strict_missing_boundary_and_constants(self):
        fit = np.arange(50, dtype=float).reshape(10, 5)
        fit[0, 0] = fit[:2, 1] = fit[:, 2] = np.nan
        fit[:, 3] = 1.0
        np.testing.assert_array_equal(p.gene_status(fit), [0, 1, 1, 2, 0])
        fit[1, 4] = np.inf
        with self.assertRaises(ValueError):
            p.gene_status(fit)

    def test_fixed_training_parameters_and_column_guard(self):
        fit = pd.DataFrame({"1": [np.nan] + list(range(1, 10)), "2": [3.0] * 10})
        train = p._prepare(fit, p.gene_status(fit))
        self.assertEqual(train.transform.genes, ("1",))
        self.assertEqual(train.raw_imputed[0, 0], 5.0)
        self.assertAlmostEqual(train.standardized.std(ddof=1), 1.0)
        self.assertAlmostEqual(train.standardized.mean(), 0.0)
        other = train.transform.apply([[np.nan], [10005]], ["1"])
        self.assertAlmostEqual(other[0, 0], 0.0)
        self.assertAlmostEqual(other[1, 0], 10000 / np.sqrt(60 / 9))
        self.assertFalse(train.transform.center.flags.writeable)
        with self.assertRaises(ValueError):
            train.transform.apply([[1]], ["wrong"])
