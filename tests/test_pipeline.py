"""End-to-end tests use invented identifiers and values exclusively."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src import experiment as runner
from src import pipeline
from src.checkpoints import Store, checksum
from src.design import m1_draws, perturb, training, zero_scale_check
from src.fixtures import fixture_source


class Isolation(unittest.TestCase):
    def setUp(self):
        self.source = fixture_source()
        self.d = self.source.design
        self.f = self.d.fits[0]
        self.t = self.source.fit_input(self.f, "B")

    def test_reserved_expression_metamorphic(self):
        # Alter only reserved and unused cells. Every training output must be bitwise invariant.
        source = fixture_source()
        ids = set(self.t.role.ids)
        hidden = [g for g in source._frame.index if g not in ids]
        source._frame.loc[hidden] = np.inf
        modified = source.fit_input(self.f, "B")
        self.assertEqual(self.t.fingerprint, modified.fingerprint)
        for field in ("median", "center", "scale"):
            np.testing.assert_array_equal(
                getattr(self.t.views.transform, field), getattr(modified.views.transform, field)
            )
        for name in (*pipeline.CORE, "elastic", "ridge"):
            with self.subTest(method=name):
                spec = pipeline.Spec(name)
                m = pipeline.train_model(self.d, self.t, spec)
                new = pipeline.train_model(self.d, modified, spec)
                self.assertEqual(checksum(m), checksum(new))
                self.assertEqual(len(set(m["genes"])), 10)
                self.assertEqual(m["training"], self.t.fingerprint)
                self.assertTrue(m["solver"]["max_abs_gradient"] < 1e-6)

    def test_auc_threshold_and_scoring_are_separate(self):
        model = pipeline.train_model(self.d, self.t, pipeline.Spec("m2"))
        before = checksum(model)
        c = self.d.role(self.f, "B", "calibration")
        test = self.d.role(self.f, "B", "test")
        frame = self.source.reserved(c, "calibration")
        eval_frame = self.source.reserved(test, "test")
        cut = pipeline.calibrate_model(self.d, model, c, frame)
        self.assertEqual(cut["thresholds"]["3"], sorted(cut["scores"])[2])
        self.assertEqual(cut["thresholds"]["2"], sorted(cut["scores"])[1])
        moved = frame.copy()
        moved.loc[:, model["genes"]] = 1e4 * np.sign(model["coef"])
        self.assertNotEqual(
            pipeline.calibrate_model(self.d, model, c, moved)["thresholds"], cut["thresholds"]
        )
        saved = checksum(cut)
        ev = pipeline.evaluate_model(self.d, model, cut, test, eval_frame)
        self.assertNotIn("metrics", ev)
        self.assertEqual(ev["calls"]["3"], [int(v >= cut["thresholds"]["3"]) for v in ev["scores"]])
        other = pipeline.train_model(self.d, self.t, pipeline.Spec("reversed"))
        with self.assertRaisesRegex(ValueError, "different model"):
            pipeline.evaluate_model(self.d, other, cut, test, eval_frame)
        removed = copy.deepcopy(cut)
        del removed["thresholds"]["2"]
        with self.assertRaisesRegex(ValueError, "threshold collection"):
            pipeline.evaluate_model(self.d, model, removed, test, eval_frame)
        ev2 = pipeline.evaluate_model(self.d, model, cut, test, eval_frame * 0)
        self.assertNotEqual(ev["scores"], ev2["scores"])
        self.assertEqual(checksum(cut), saved)
        self.assertEqual(checksum(model), before)
        with self.assertRaises(ValueError):
            pipeline.calibrate_model(self.d, model, test, eval_frame)
        with self.assertRaises(ValueError):
            pipeline.evaluate_model(self.d, model, cut, c, frame)
        with self.assertRaises(ValueError):
            pipeline.calibrate_model(self.d, model, c, frame.iloc[::-1])
        tampered = copy.deepcopy(cut)
        tampered["thresholds"]["3"] += 1
        with self.assertRaises(ValueError):
            pipeline.evaluate_model(self.d, model, tampered, test, eval_frame)

    def test_training_and_subset_guards(self):
        role = self.t.role
        c = self.d.role(self.f, "B", "calibration")
        invalid = replace(role, ids=(*role.ids[:-1], c.ids[0]))
        with self.assertRaises(ValueError):
            training(self.d, invalid, self.t.raw)
        with self.assertRaises(ValueError):
            training(self.d, role, self.t.raw.iloc[::-1])
        with self.assertRaises(ValueError):
            training(self.d, role, self.t.raw, np.ones(self.t.raw.shape[1]))
        with self.assertRaises(ValueError):
            self.source.reserved(role, "test")
        g = self.d.subset(role, "m1", 1)
        substitute = self.d.subset(role, "m1", 2)
        for bad in [substitute, (g[0][::-1], *g[1:]), (g[0], g[1], (*g[2][:-1], c.ids[0]))]:
            with self.assertRaises(ValueError):
                self.d.subset(role, "m1", 1, supplied=bad)
        with self.assertRaises(ValueError):
            self.d.subset(role, "m1", 301)
        with self.assertRaises(ValueError):
            next(m1_draws(self.d, self.t, 99))

    def test_subdraw_filter_is_relearned(self):
        fac = fixture_source()
        g = self.d.subset(self.t.role, "m1", 1)
        selected = [key for group in g for key in group]
        col = fac._frame.columns[5]
        fac._frame.loc[selected, col] = 1
        t = fac.fit_input(self.f, "B")
        index = t.views.transform.genes.index(col)
        _, labels, ix = next(m1_draws(self.d, t, 100))
        self.assertEqual(list(labels).count("T"), 20)
        self.assertNotIn(index, ix)
        for arm in ("B-H14", "B-H15"):
            tr = fac.fit_input(self.f, arm)
            _, labels, ix = next(m1_draws(self.d, tr, 100))
            self.assertEqual([list(labels).count(c) for c in "THA"], [20, 10, 10])
        p = perturb(self.d, t, 24, 1, 1)
        with self.assertRaises(ValueError):
            next(m1_draws(self.d, p, 100, (24, 1, 2)))

    def test_stress_and_tie_rules(self):
        out = pipeline.stability_pair(self.d, self.t, 20, 2, ("m2", "reversed"))
        self.assertEqual(out["m2"], out["reversed"])
        for k in (5, 20):
            model = pipeline.train_model(self.d, self.t, pipeline.Spec("m2", k=k, tie=2))
            self.assertEqual(len(model["genes"]), k)
        r = pipeline.Spec("random", replicate=6)
        ordered = pipeline.train_model(self.d, self.t, r)["genes"]
        self.assertEqual(pipeline.train_model(self.d, self.t, r)["genes"], ordered)
        with self.assertRaises(KeyError):
            pipeline.choose(self.d, self.t, pipeline.Spec("random", replicate=101))

    def test_m1_extension_and_secondary_retraining(self):
        result = pipeline.choose(self.d, self.t, pipeline.Spec("m1", draws=300))
        self.assertEqual(result["diagnostics"]["draws"], 300)
        for method in pipeline.WEIGHTED:
            model = pipeline.train_model(self.d, self.t, pipeline.Spec(method, rank=2))
            cal = self.d.role(self.f, "B", "calibration")
            cut = pipeline.calibrate_model(
                self.d, model, cal, self.source.reserved(cal, "calibration")
            )
            self.assertEqual(set(cut["thresholds"]), {"2"})
        pseudo = pipeline.train_model(self.d, self.t, pipeline.Spec("pseudo", replicate=2))
        self.assertEqual(pseudo["solver"]["group_weights"], {"T": 0.5, "A": 0.25, "H": 0.25})

    def test_duplicate_donor_tampering_rejected(self):
        role = self.t.role
        tampered = replace(role, donors=(role.donors[1], *role.donors[1:]))
        with self.assertRaisesRegex(ValueError, "Wrong fitting role"):
            training(self.d, tampered, self.t.raw)

    def test_zero_scale_sensitivity_is_separate(self):
        role = self.t.role
        fac = fixture_source()
        target = fac._frame.columns[9]
        fac._frame.loc[list(role.ids), target] = [int(t == "T") for t in role.tissue]
        parent = fac.fit_input(role.fit, role.arm)
        reduced, ids = zero_scale_check(parent)
        self.assertEqual(ids, [target])
        self.assertIn(target, parent.raw)
        self.assertNotIn(target, reduced.raw)
        self.assertEqual(parent.role, reduced.role)
        self.assertEqual(parent.universe, reduced.universe)

    def test_each_frozen_design_and_scope(self):
        self.assertEqual(len(runner.plan(self.d)), 300)
        for fit in self.d.fits:
            controls = set()
            for arm in runner.schedules.ARMS:
                role = self.d.role(fit, arm, "train")
                c = self.d.role(fit, arm, "calibration")
                test = self.d.role(fit, arm, "test")
                self.assertFalse(set(role.donors) & set(c.donors))
                self.assertFalse(set(role.donors) & set(test.donors))
                self.assertFalse(set(c.donors) & set(test.donors))
                controls.add((c.ids, test.ids))
                specs = pipeline.policies(fit, arm)
                self.assertEqual(sum(s.method == "random" for s in specs), 100)
                self.assertFalse({"m3", "m4", "m5"} & {s.method for s in specs})
                if arm.startswith("B"):
                    self.assertTrue({"m1", "m2", "reversed"} <= {s.method for s in specs})
                    self.assertEqual(sum(s.method == "pseudo" for s in specs), 20)
                    self.assertEqual(any(s.draws == 300 for s in specs), fit.startswith("r01"))
            self.assertEqual(len(controls), 1)


class Recovery(unittest.TestCase):
    def test_end_to_end_interrupted_and_resumed(self):
        with TemporaryDirectory() as name:
            path = Path(name)
            src = fixture_source()
            run = runner.Runner(src, path, smoke=True)
            with self.assertRaisesRegex(ValueError, "Incomplete prerequisite"):
                run.run("calibrate")
            original = pipeline.train_model
            counter = []

            def interrupted(*args):
                if len(counter) == 2:
                    raise KeyboardInterrupt
                counter.append(args[2].label)
                return original(*args)

            with (
                patch.object(pipeline, "train_model", side_effect=interrupted),
                patch.object(
                    src,
                    "reserved",
                    side_effect=AssertionError("Reserved data opened while training"),
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run.run("train")
            self.assertEqual(run.store.written, 2)
            first = run.store.file("train/r01_f01_d1/A-H/pooled")
            saved = first.read_bytes()
            (first.parent / "incomplete.part").write_bytes(b"interrupted")
            again = runner.Runner(src, path, smoke=True)
            with patch.object(src, "reserved", side_effect=AssertionError("Early reserved read")):
                again.run("train")
            self.assertEqual(again.store.reused, 2)
            self.assertEqual(first.read_bytes(), saved)
            with self.assertRaisesRegex(ValueError, "Incomplete prerequisite"):
                again.run("evaluate")
            with patch.object(src, "fit_input", side_effect=AssertionError("Unexpected refit")):
                again.run("calibrate")
                with patch.object(
                    runner.metrics, "evaluate", side_effect=AssertionError("Premature metric")
                ):
                    again.run("evaluate")
                again.run("summarize")
            summary, _ = again.store.get("summary/contrasts")
            self.assertEqual(summary["mode"], "synthetic")
            self.assertIn("A-k3", summary)
            self.assertIn("B-k3", summary)
            self.assertIn("B-retrain-k2", summary)
            self.assertEqual(summary["B-k3"]["right_policy"][1], "reversed")
            frozen = runner.Runner(src, path, smoke=True)
            with (
                patch.object(src, "fit_input", side_effect=AssertionError),
                patch.object(src, "reserved", side_effect=AssertionError),
            ):
                report = frozen.run()
            self.assertEqual(report["saved"], 0)
            self.assertGreater(report["reused"], 100)
            for arm in runner.schedules.ARMS:
                prints = set()
                for spec in frozen.schedule["r01_f01_d1", arm]:
                    key = "r01_f01_d1/" + arm + "/" + spec.label
                    model, _ = frozen.store.get("train/" + key)
                    prints.add(checksum(model["training"]))
                    ev, _ = frozen.store.get("evaluate/" + key)
                    if "infeasible" not in ev:
                        self.assertEqual(
                            tuple(ev["test_ids"]), src.design.role("r01_f01_d1", arm, "test").ids
                        )
                self.assertEqual(len(prints), 1)
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                runner.Runner(fixture_source(seed=900), path, smoke=True)
            self.assertIn("interrupted", (path / "events.jsonl").read_text())
            frozen.store.file("stability/r01_f01_d1/24-1").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                frozen.run("summarize")

    def test_checksums_parents_and_nonfinite_values(self):
        with TemporaryDirectory() as name:
            store = Store(name, {"mode": "synthetic"})
            _, h = store.step("fit/one", lambda: {"value": 42})
            store.step("next", lambda: {"value": 43}, [h])
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                store.get("next", ["different"])
            with self.assertRaises(ValueError):
                store.step("bad", lambda: {"invalid": float("nan")})
            self.assertFalse(store.file("bad").exists())
            p = store.file("fit/one")
            p.write_bytes(p.read_bytes()[:8])
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                store.step("fit/one", lambda: {"value": 1})

    def test_cli_rejects_non_fixture_mode_and_path_escape(self):
        for args in (
            ["real"],
            ["synthetic", "--run", "../escape"],
            ["synthetic", "--input", "outside.csv"],
        ):
            with (
                self.subTest(args=args),
                patch("sys.argv", ["runner", *args]),
                patch.object(runner, "fixture_source", side_effect=AssertionError),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)

    def test_plan_does_not_generate_expression_or_write_results(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(runner, "ROOT", Path(folder)),
            patch.object(runner, "fixture_source", side_effect=AssertionError),
            patch("sys.argv", ["runner", "plan"]),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            runner.main()
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["mode"], "synthetic")
            self.assertEqual(report["scheduled_models"], 47580)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
