"""Regression checks on artificial arrays. No external input required."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from src import design, pipeline, selectors
from src.checkpoints import checksum
from src.fixtures import fixture_source


class CachedPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = fixture_source(p=72)
        cls.d = cls.source.design
        cls.f = cls.d.fits[0]

    def test_reference_dense_and_missing_draws(self):
        for dense in (False, True):
            source = fixture_source()
            if dense:
                source._frame = source._frame.fillna(0.0)
            for arm in ("B", "B-H14", "B-H15"):
                t = source.fit_input(self.f, arm)
                got = design.m1_draws(self.d, t, 100)
                for i in range(1, 4):
                    ids = sum(self.d.subset(t.role, "m1", i), ())
                    _, *expected = design._slice(t, ids)
                    for x, y in zip(next(got), expected, strict=True):
                        np.testing.assert_array_equal(x, y)

    def test_sparse_ballots_match_dense_flags(self):
        genes = tuple(map(str, range(72)))
        seeds = tuple(self.d.seed("gene_tie", "all", i) for i in range(4))
        rng = np.random.default_rng(104)
        for values in [
            np.zeros(72),
            np.ones(72),
            rng.integers(-2, 3, 72),
            rng.normal(size=72),
            1 + 1e-14 * rng.normal(size=72),
        ]:
            for key, pair in zip(seeds, selectors._ballots(values, genes, seeds), strict=True):
                flags = selectors._shortlist(values, genes, key)
                for i, idx in enumerate(pair):
                    np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(flags[i]))

    def test_cache_same_input_only_and_ties(self):
        src = fixture_source(p=72)
        # All columns identical, so every top-50 ballot has a split tie.
        src._frame.iloc[:, :] = np.broadcast_to(
            src._frame.iloc[:, 0].to_numpy()[:, None], src._frame.shape
        )
        t = src.fit_input(self.f, "B")
        cache = pipeline.FitCache(t)
        for m in ("stability_min", "m1", "stability_pool"):
            for tie in (3, 0, 1, 2):
                s = pipeline.Spec(m, tie=tie)
                result = pipeline.choose(self.d, t, s, cache=cache)
                self.assertEqual(result, pipeline.choose(self.d, t, s))
                self.assertEqual(result["diagnostics"]["draws"], 100)
        with self.assertRaisesRegex(ValueError, "training inputs"):
            pipeline.choose(self.d, src.fit_input(self.f, "B-H14"), s, cache=cache)
        with self.assertRaisesRegex(ValueError, "schedules"):
            cache.bind(object(), t)

    def test_cached_models_include_all_diagnostics(self):
        t = self.source.fit_input(self.f, "B")
        cache = pipeline.FitCache(t)
        specs = [
            pipeline.Spec(m)
            for m in (
                "m1",
                "stability_min",
                "stability_pool",
                "pooled",
                "signed_min",
                "m2",
                "reversed",
                "weighted_pool",
            )
        ]
        specs += [
            pipeline.Spec("m1", k=5),
            pipeline.Spec("m1", draws=300),
            pipeline.Spec("reversed", rank=2),
            pipeline.Spec("m2", tie=1),
            pipeline.Spec("random", replicate=1),
            pipeline.Spec("pseudo", replicate=1),
        ]
        for s in specs:
            with self.subTest(policy=s.label):
                self.assertEqual(
                    checksum(pipeline.train_model(self.d, t, s, cache)),
                    checksum(pipeline.train_model(self.d, t, s)),
                )

    def test_every_stress_draw_checked_and_counted(self):
        t = self.source.fit_input(self.f, "B")
        key = (20, 1, 2)
        p = design.perturb(self.d, t, *key)
        with patch.object(self.d, "subset", wraps=self.d.subset) as checked:
            fast = pipeline.choose(self.d, p, pipeline.Spec("m1"), key)
        self.assertEqual(
            [x.args[2] for x in checked.call_args_list if x.args[1] == "m1"], list(range(1, 101))
        )

        # Literal reference. Rebuild every individual row slice independently.
        def original():
            for i in range(1, 101):
                groups = tuple(
                    tuple(
                        design.frozen._rank(
                            [g for g, tissue in zip(p.role.ids, p.role.tissue) if tissue == c],
                            f"{p.role.fit}/B/m1/{i}/1/{c}",
                        )[:20]
                    )
                    for c in "THA"
                )
                yield design._slice(p, sum(groups, ()))[1:]

        slow = selectors.select(
            "m1",
            p.views.raw_imputed,
            p.role.tissue,
            p.views.transform.genes,
            seed=self.d.seed("gene_tie", "all", 0),
            draws=original(),
        )
        self.assertEqual(fast, slow)
        bad = replace(p, role=replace(p.role, ids=p.role.ids[::-1]))
        with self.assertRaisesRegex(ValueError, "Stability parent"):
            next(design.m1_draws(self.d, bad, 100, key))

    def test_panel_effects_true_sources_and_order(self):
        for arm in ("A-H", "A-independent", "A-paired", "B", "B-H14", "B-H15"):
            t = self.source.fit_input(self.f, arm)
            genes = [t.views.transform.genes[j] for j in (7, 2, 0)]
            observed = pipeline.panel_effects(t, genes)
            labs = np.asarray(t.role.tissue)
            self.assertEqual(set(observed), set(labs) - {"T"})
            groups = {k: t.views.raw_imputed[labs == k][:, [7, 2, 0]] for k in set(labs)}
            ss = sum(((x - x.mean(axis=0)) ** 2).sum(axis=0) for x in groups.values())
            scale = np.sqrt(ss / (len(labs) - len(groups)))
            for k, values in observed.items():
                delta = groups["T"].mean(axis=0) - groups[k].mean(axis=0)
                np.testing.assert_allclose(values, delta / scale, rtol=1e-12, atol=1e-14)
            with self.assertRaisesRegex(ValueError, "Invalid panel"):
                pipeline.panel_effects(t, genes + ["unknown"])


if __name__ == "__main__":
    unittest.main()
