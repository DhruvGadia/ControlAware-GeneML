"""Synthetic recovery and phase-boundary tests. Never open biological inputs."""

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src import experiment, pipeline
from src.checkpoints import Store, checksum, encode
from src.fixtures import fixture_source


class Seals(unittest.TestCase):
    def tiny(self, folder):
        source = fixture_source()
        fit = source.design.fits[0]
        schedule = {(fit, "A-H"): (pipeline.Spec("pooled"),)}
        with patch.object(experiment, "plan", return_value=schedule):
            return experiment.Runner(source, folder, smoke=True)

    def test_single_writer_and_unlock_after_interrupt(self):
        with TemporaryDirectory() as folder:
            owner = Store(folder, {"scope": "test"})
            second = Store(folder, {"scope": "test"})
            with self.assertRaises(KeyboardInterrupt):
                with owner.writer():
                    with self.assertRaisesRegex(RuntimeError, "exclusive run lock"):
                        with second.writer():
                            self.fail("Accepted a concurrent writer")
                    raise KeyboardInterrupt
            with second.writer():
                second.verify_manifest()

    def test_manifest_changed_after_creation(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            (Path(folder) / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                run.run("train")

    def test_non_fixture_inputs_rejected_before_access(self):
        for source in (
            SimpleNamespace(mode="real"),
            SimpleNamespace(mode="unknown"),
            SimpleNamespace(),
        ):
            with self.subTest(source=source), TemporaryDirectory() as folder:
                with self.assertRaisesRegex(PermissionError, "Only synthetic"):
                    experiment.Runner(source, folder)
                with self.assertRaisesRegex(PermissionError, "Only synthetic"):
                    experiment.run_manifest(source, True, {})
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_resume_rechecks_source_mode_before_work(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            run.source = SimpleNamespace(mode="real")
            with self.assertRaisesRegex(PermissionError, "Only synthetic"):
                run.run("train")
            self.assertFalse((Path(folder) / "train").exists())

    def test_fixture_label_cannot_authorize_modified_arrays(self):
        with TemporaryDirectory() as folder:
            source = fixture_source()
            source._frame.iloc[0, 0] += 1
            with self.assertRaisesRegex(PermissionError, "differs from"):
                experiment.Runner(source, folder, smoke=True)
            self.assertEqual(list(Path(folder).iterdir()), [])
            run = self.tiny(folder)
            run.source._frame.iloc[0, 0] += 1
            with self.assertRaisesRegex(PermissionError, "differs from"):
                run.run("train")
            self.assertFalse((Path(folder) / "train").exists())

    def test_resume_rejects_a_different_valid_fixture(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            run.source = fixture_source(seed=987)
            with self.assertRaisesRegex(PermissionError, "changed after initialization"):
                run.run("train")
            self.assertFalse((Path(folder) / "train").exists())

    def test_sealed_model_missing_cannot_trigger_refit(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            run.run("train")
            path = run.store.file(next(run._stage_keys("train")))
            path.rename(path.with_suffix(".lost"))
            with patch.object(run.source, "fit_input", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "Incomplete prerequisite"):
                    run.run()

    def test_missing_seal_cannot_reopen_completed_phase(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            run.run("train")
            path = run.store.file("seals/train")
            path.rename(path.with_suffix(".lost"))
            with self.assertRaisesRegex(ValueError, "Previously saved phase seal"):
                run.run("train")
            self.assertFalse(path.exists())

    def test_rehashed_substitution_fails_before_calibration(self):
        with TemporaryDirectory() as folder:
            run = self.tiny(folder)
            run.run("train")
            key = next(run._stage_keys("train"))
            path = run.store.file(key)
            obj = json.loads(gzip.decompress(path.read_bytes()))
            obj.pop("sha256")
            obj["value"]["intercept"] += 1
            obj["sha256"] = checksum(obj)
            path.write_bytes(gzip.compress(encode(obj)))
            run.store.get(key, ())  # Individual internal checksum now agrees.
            with patch.object(run.source, "reserved", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "seal mismatch"):
                    run.run("calibrate")

    def test_calibration_ties_included(self):
        sample = {"scores": [0.0] + [1.0] * 5 + [2.0] * 14, "thresholds": {"3": 1.0}}
        result = experiment.calibration_summary(sample, "3")
        self.assertEqual(result["sensitivity"], 19 / 20)
        self.assertEqual(result["at_threshold"], 5)

    def test_all_seals_and_perturbation_groups(self):
        with TemporaryDirectory() as folder:
            run = experiment.Runner(fixture_source(), folder, smoke=True)
            run.run()
            parent = []
            for phase in experiment.PHASES:
                info, h = run.store.get("seals/" + phase, parent)
                self.assertEqual(info["count"], len(list(run._stage_keys(phase))))
                parent = [h]
            fit = run.order[0]
            policy = run.store.get("summary/B/m2/k3")[0]
            self.assertEqual(policy["per_fit"][fit]["calibration"]["n"], 20)
            table = run.store.get("summary/perturbations")[0]
            self.assertEqual(set(table), {"20", "24"})
            for size, methods in table.items():
                self.assertEqual(set(methods), set(pipeline.CORE))
                raw = run.store.get(f"stability/{fit}/{size}-1")[0]
                for name, report in methods.items():
                    value = raw[name]["jaccard"]
                    self.assertEqual(report["mean_jaccard"], value)
                    self.assertEqual(report["per_fit"][fit]["pairs"]["1"], value)


if __name__ == "__main__":
    unittest.main()
