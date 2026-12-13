"""Run the synthetic feature-selection demonstration or inspect its schedule.

The CLI accepts no external datasets. A checkpoint is reusable only within
the same fixture, schedule, source version and runtime.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict
from math import fsum

from . import metrics, pipeline, schedules
from .checkpoints import Store, checksum, runtime
from .design import ExpressionSource, zero_scale_check
from .fixtures import fixture_design, fixture_source
from .guards import ROOT, require
from .selectors import Infeasible

PHASES = ("train", "calibrate", "evaluate", "summarize")
PRIMARY = (
    ("A-H", "pooled"),
    ("A-independent", "pooled"),
    ("B", "m2"),
    ("B", "reversed"),
    ("B", "m1"),
)


def plan(design, smoke=False):
    fits = design.fits[:1] if smoke else design.fits
    return {(fit, a): pipeline.policies(fit, a, smoke) for fit in fits for a in schedules.ARMS}


def arm_key(fit, arm, spec):
    return f"{fit}/{arm}/{spec.label}"


def _require_fixture(source):
    """Check the fixture itself, not just its label, before opening a stage."""
    if getattr(source, "mode", None) != "synthetic" or type(source) is not ExpressionSource:
        raise PermissionError("Only synthetic fixtures can be used in this runner.")
    seed, width = getattr(source, "seed", None), getattr(source, "p", None)
    if type(seed) is not int or type(width) is not int or width != source._frame.shape[1]:
        raise PermissionError("Expected a reproducible fixture seed and width.")
    generated = fixture_source(seed=seed, p=width)
    if (
        source.design is not generated.design
        or source.fingerprint != generated.fingerprint
        or not source._frame.equals(generated._frame)
    ):
        raise PermissionError("Input differs from the generated synthetic fixture.")


def run_manifest(source, smoke, schedule):
    _require_fixture(source)
    return dict(
        mode=source.mode,
        profile="smoke" if smoke else "full",
        inputs=source.fingerprint,
        splits=source.design.fingerprint,
        runtime=runtime(),
        plan=checksum([(f, a, [asdict(s) for s in specs]) for (f, a), specs in schedule.items()]),
        evidence="software fixture only",
    )


def _case(model, role):
    return model["fit_id"] == role.fit and model["arm"] == role.arm


def calibration_summary(cut, rank):
    """Empirical sensitivity in the reserved tumors, including logit ties."""
    scores = cut["scores"]
    threshold = cut["thresholds"][rank]
    require(threshold == metrics.calibrate(scores, k=int(rank)), "Inconsistent calibration scores")
    n_positive = sum(x >= threshold for x in scores)
    return dict(
        threshold=threshold,
        n=len(scores),
        n_positive=n_positive,
        sensitivity=n_positive / len(scores),
        at_threshold=sum(x == threshold for x in scores),
    )


class Runner:
    """All training precedes all calibration. All calibration precedes evaluation."""

    def __init__(self, source, path, *, smoke=False):
        _require_fixture(source)
        self.source = source
        self._input_fingerprint = source.fingerprint
        self.design = source.design
        self.smoke = smoke
        self.schedule = plan(self.design, smoke)
        manifest = run_manifest(source, smoke, self.schedule)
        self.store = Store(path, manifest)
        self.order = tuple(dict.fromkeys(fit for fit, arm in self.schedule))

    def _pairs(self):
        return [(n, i) for n in (24, 20) for i in range(1, 2 if self.smoke else 21)]

    def _stage_keys(self, phase):
        if phase == "summarize":
            for arm, label, rank in self._summary_plan():
                yield f"summary/{arm}/{label}/k{rank}"
            yield from (
                "summary/reference_distributions",
                "summary/contrasts",
                "summary/perturbations",
            )
            return
        for (fit, arm), methods in self.schedule.items():
            for spec in methods:
                yield f"{phase}/" + arm_key(fit, arm, spec)
            if phase == "train" and arm == "B":
                for n, i in self._pairs():
                    yield f"stability/{fit}/{n}-{i}"

    def _seal(self, phase, prior, parents, *, create):
        """Bind ordered checkpoint hashes to the preceding verified phase.

        A fresh process re-reads the entire prefix of completed stages. Within
        this single-writer pass retain only small parent hashes between phases.
        """
        seal_key = "seals/" + phase
        dependencies = [] if prior is None else [prior]
        if not create:
            saved, seal = self.store.get(seal_key, dependencies)
        hashes = []
        next_parents = {}
        for key in self._stage_keys(phase):
            suffix = key.split("/", 1)[1]
            expected = (
                parents[suffix]
                if phase in ("calibrate", "evaluate")
                else dependencies
                if phase == "summarize"
                else ()
            )
            _, h = self.store.get(key, expected)
            hashes.append(h)  # Each hash already includes its key, parent hashes and run scope.
            if phase in ("train", "calibrate") and not key.startswith("stability/"):
                next_parents[suffix] = (*expected, h)
        current = dict(phase=phase, count=len(hashes), ordered_sha256=checksum(hashes))
        if create:
            saved, seal = self.store.step(seal_key, lambda: current, dependencies)
        else:
            self.store.reused += len(hashes) + 1
        require(current == saved, "Ordered checkpoint seal mismatch for " + phase)
        return seal, next_parents

    def _training(self):
        for (fit, arm), specs in self.schedule.items():
            cache = None

            def training():
                nonlocal cache
                if cache is None:
                    t = self.source.fit_input(fit, arm)
                    cache = t, zero_scale_check(t), pipeline.FitCache(t)
                return cache

            common = None
            for spec in specs:
                key = arm_key(fit, arm, spec)

                def produce():
                    t, (reduced, flags), fit_cache = training()
                    try:
                        model = pipeline.train_model(self.design, t, spec, fit_cache)
                    except Infeasible as exc:
                        if spec.method not in ("chga", "gradient", "intersection", "elastic"):
                            raise
                        return dict(
                            fit_id=fit,
                            arm=arm,
                            policy=spec.label,
                            training=t.fingerprint,
                            infeasible=str(exc),
                        )
                    model["training_effects"] = pipeline.panel_effects(t, model["genes"])
                    if flags:
                        model["zero_scale_exclusions"] = flags
                        try:
                            if reduced is None:
                                raise Infeasible("No genes after zero-scale sensitivity exclusion")
                            model["zero_scale_check"] = pipeline.train_model(
                                self.design, reduced, spec
                            )
                            alt = model["zero_scale_check"]
                            alt["training_effects"] = pipeline.panel_effects(reduced, alt["genes"])
                        except Infeasible as exc:
                            model["zero_scale_check"] = {"infeasible": str(exc)}
                    return model

                model, _ = self.store.step("train/" + key, produce)
                if common is None:
                    common = model["training"]
                require(model["training"] == common, "Methods received different training inputs")
                require(
                    _case(model, self.design.role(fit, arm, "train"))
                    and model["policy"] == spec.label,
                    "Wrong model",
                )
            if arm == "B":
                for n, i in self._pairs():
                    self.store.step(
                        f"stability/{fit}/{n}-{i}",
                        lambda: pipeline.stability_pair(self.design, training()[0], n, i),
                    )

    def _score(self, phase, verified):
        is_cal = phase == "calibrate"
        for (fit, arm), specs in self.schedule.items():
            role = self.design.role(fit, arm, "calibration" if is_cal else "test")
            frame = None
            for spec in specs:
                key = arm_key(fit, arm, spec)
                model, h = self.store.get("train/" + key, ())
                parents = [h]
                if not is_cal:
                    cut, ch = self.store.get("calibrate/" + key, [h])
                    parents.append(ch)
                require(
                    tuple(parents) == verified[key], "Model or cutoff changed after the phase seal"
                )

                def produce():
                    nonlocal frame
                    if "infeasible" in model:
                        return {"infeasible": model["infeasible"]}
                    if frame is None:
                        frame = self.source.reserved(role, role.role)

                    def apply(fitted, thresholds):
                        if "infeasible" in fitted:
                            return {"infeasible": fitted["infeasible"]}
                        if is_cal:
                            return pipeline.calibrate_model(self.design, fitted, role, frame)
                        return pipeline.evaluate_model(self.design, fitted, thresholds, role, frame)

                    out = apply(model, None if is_cal else cut)
                    if "zero_scale_check" in model:
                        out["zero_scale_check"] = apply(
                            model["zero_scale_check"], None if is_cal else cut["zero_scale_check"]
                        )
                    return out

                self.store.step(phase + "/" + key, produce, parents)

    def _policy(self, arm, label, fits, rank):
        from .explanations import explain

        calls, models, tests, skipped, folds = [], [], [], {}, []
        zero_calls, zero_exclusions, zero_missing = [], {}, []
        for fit in fits:
            key = fit + "/" + arm + "/" + label
            model, h = self.store.get("train/" + key, ())
            cut, ch = self.store.get("calibrate/" + key, [h])
            ev, _ = self.store.get("evaluate/" + key, [h, ch])
            if "infeasible" in ev:
                skipped[fit] = ev["infeasible"]
                continue
            m = metrics.evaluate(ev["scores"], ev["tissue"], ev["donors"], ev["thresholds"][rank])
            require(m["calls"] == ev["calls"][rank], "Stored calls disagree with sealed scores")
            m["calibration"] = calibration_summary(cut, rank)
            require(
                m["calibration"]["threshold"] == ev["thresholds"][rank],
                "Test cutoff differs from calibration",
            )
            models.append(model)
            tests.append(ev)
            folds.append(m)
            for d, t, y in zip(ev["donors"], ev["tissue"], m["calls"], strict=True):
                calls.append(dict(fit_id=fit, donor_id=d, tissue=t, call=y))
            alternate = ev.get("zero_scale_check", ev)
            if "zero_scale_check" in ev:
                zero_exclusions[fit] = model["zero_scale_exclusions"]
            if "infeasible" in alternate:
                zero_missing.append(fit)
            else:
                for d, t, y in zip(
                    ev["donors"], ev["tissue"], alternate["calls"][rank], strict=True
                ):
                    zero_calls.append(dict(fit_id=fit, donor_id=d, tissue=t, call=y))
        res = dict(
            scheduled=len(fits),
            completed=len(models),
            infeasible=skipped,
            complete_support=len(models) == len(fits),
        )
        if models:
            if zero_exclusions:
                res["zero_scale_check"] = dict(
                    excluded=zero_exclusions,
                    infeasible=zero_missing,
                    calls=None if skipped or zero_missing else metrics.aggregate(zero_calls),
                )
            res["discrimination"] = metrics.discrimination_summary(folds)
            res["per_fit"] = {
                m["fit_id"]: {k: v for k, v in fold.items() if k != "calls"}
                for m, fold in zip(models, folds, strict=True)
            }
            if not skipped:
                res["calls"] = metrics.aggregate(calls)
            if label != "all_ridge":
                res["stability"] = metrics.stability(
                    [m["genes"] for m in models], models[0]["training"]["annotation_universe"]
                )
                if label in pipeline.CORE and rank == "3":
                    res["explanation"] = explain(models, tests)
        return res, calls, models

    def _summary_plan(self):
        policies = defaultdict(list)
        for (fit, arm), specs in self.schedule.items():
            for s in specs:
                for rank in ("2",) if s.rank == 2 else ("3", "2"):
                    policies[arm, s.label, rank].append(fit)
        return policies

    def _perturbations(self):
        """Keep independent perturbation sizes separate and preserve pair indices."""
        by_size = {}
        for fit in self.order:
            for n, i in self._pairs():
                pair, _ = self.store.get(f"stability/{fit}/{n}-{i}", ())
                require(set(pair) == set(pipeline.CORE), "Incomplete perturbation methods")
                methods = by_size.setdefault(str(n), {})
                for method, stat in pair.items():
                    a, b = map(set, stat["panels"])
                    require(
                        len(a) == len(b) == 10 and stat["jaccard"] == len(a & b) / len(a | b),
                        "Inconsistent perturbation overlap",
                    )
                    entry = methods.setdefault(method, {"per_fit": {}})
                    values = entry["per_fit"].setdefault(fit, {"pairs": {}})
                    values["pairs"][str(i)] = stat["jaccard"]
        for methods in by_size.values():
            for entry in methods.values():
                all_pairs = []
                for values in entry["per_fit"].values():
                    pairs = values["pairs"].values()
                    values["mean_jaccard"] = fsum(pairs) / len(pairs)
                    all_pairs.extend(pairs)
                entry["n_pairs"] = len(all_pairs)
                entry["mean_jaccard"] = fsum(all_pairs) / len(all_pairs)
        return by_size

    def _summarize(self, seal):
        from .explanations import compare_panels

        policies = self._summary_plan()
        main = {}
        reference_distributions = defaultdict(list)
        for (arm, label, rank), fits in policies.items():

            def make():
                res, rows, models = self._policy(arm, label, fits, rank)
                return res

            summary_key = f"summary/{arm}/{label}/k{rank}"
            if (
                (arm, label) in PRIMARY
                or (arm == "B" and label in pipeline.CORE)
                or (arm == "A-paired" and label == "pooled")
                or (
                    arm.startswith("B")
                    and label in ("m2", "reversed", "m2-rank2", "reversed-rank2")
                )
            ):
                report, rows, models = self._policy(arm, label, fits, rank)
                self.store.step(summary_key, lambda: report, [seal])
                require(len(models) == len(fits), "Primary support is incomplete")
                main[arm, label, rank] = (rows, models)
            else:
                report, _ = self.store.step(summary_key, make, [seal])
                if label.startswith(("random-", "pseudo-")) and "calls" in report:
                    parts = report["calls"]
                    reference_distributions[arm + "/" + label.split("-")[0] + "/k" + rank].append(
                        dict(
                            panel=label,
                            sensitivity=parts["sensitivity"],
                            specificity=parts["specificity"],
                            worst_specificity=parts["worst_specificity"],
                        )
                    )
        self.store.step(
            "summary/reference_distributions", lambda: dict(reference_distributions), [seal]
        )
        keys = [
            self.design.seed("donor_bootstrap", "all", i)
            for i in range(1, 17 if self.smoke else 2001)
        ]

        def paired(a, b, experiment, primary=False):
            l, lm = main[a]
            r, rm = main[b]
            return dict(
                left_policy=a,
                right_policy=b,
                endpoints=metrics.contrast(l, r, experiment, keys if primary else ()),
                panel_overlap=compare_panels(lm, rm),
            )

        def contrasts():
            output = {"mode": self.source.mode, "profile": "smoke" if self.smoke else "full"}
            for k in ("3", "2"):
                output["A-k" + k] = paired(
                    ("A-H", "pooled", k), ("A-independent", "pooled", k), "A", k == "3"
                )
                for arm in ("B", "B-H14", "B-H15"):
                    output[arm + "-k" + k] = paired(
                        (arm, "m2", k), (arm, "reversed", k), "B", arm == "B" and k == "3"
                    )
            for arm in ("A-H", "A-independent"):
                output[arm + "-paired"] = paired(
                    (arm, "pooled", "3"), ("A-paired", "pooled", "3"), "A"
                )
            for arm in ("B", "B-H14", "B-H15"):
                output[arm + "-retrain-k2"] = paired(
                    (arm, "m2-rank2", "2"), (arm, "reversed-rank2", "2"), "B"
                )
            for m in ("m1", "pooled", "signed_min", "min_auc"):
                output["B-vs-" + m] = paired(("B", "m2", "3"), ("B", m, "3"), "B")
            return output

        self.store.step("summary/contrasts", contrasts, [seal])
        self.store.step("summary/perturbations", self._perturbations, [seal])

    def run(self, phase="all"):
        _require_fixture(self.source)
        if (
            self.source.fingerprint != self._input_fingerprint
            or self.source.design is not self.design
        ):
            raise PermissionError("Synthetic input changed after initialization.")
        require(phase in PHASES + ("all",), "Unknown phase")
        with self.store.writer():
            self.store.verify_manifest()
            prior, parents = None, {}
            for index, name in enumerate(PHASES):
                self.store.log(name, "start")
                try:
                    create = (
                        phase in ("all", name) and not self.store.file("seals/" + name).exists()
                    )
                    if create:
                        # A missing upstream seal with downstream work is damage,
                        # not permission to regenerate already consumed inputs.
                        require(
                            not self.store.seal_logged(name),
                            "Previously saved phase seal missing: " + name,
                        )
                        for later in PHASES[index + 1 :]:
                            folder = "summary" if later == "summarize" else later
                            require(
                                not self.store.file("seals/" + later).exists()
                                and not (self.store.root / folder).exists(),
                                "Missing phase seal before downstream checkpoints: " + name,
                            )
                        if name == "train":
                            self._training()
                        elif name == "summarize":
                            self._summarize(prior)
                        else:
                            self._score(name, parents)
                    prior, parents = self._seal(name, prior, parents, create=create)
                except BaseException as exc:
                    self.store.log(
                        name,
                        "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error_type=type(exc).__name__,
                    )
                    raise
                self.store.log(name, "complete" if create else "verified", seal=prior)
                if phase == name:
                    break
        return dict(saved=self.store.written, reused=self.store.reused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "synthetic"), nargs="?", default="plan")
    parser.add_argument("--stage", choices=PHASES + ("all",), default="all")
    parser.add_argument("--run", default="fixture-v1", help="Local synthetic checkpoint ID")
    parser.add_argument(
        "--full", action="store_true", help="Run the full synthetic grid (expensive)"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run):
        parser.error("Use a simple local run ID")
    if args.mode == "plan":
        design = fixture_design()
        planned = plan(design)
        print(
            json.dumps(
                dict(
                    mode="synthetic",
                    profile="full",
                    fits=len(design.fits),
                    arms=len(planned),
                    scheduled_models=sum(map(len, planned.values())),
                    source_sha256=checksum(runtime()["source"]),
                    calibration="separate, after all training",
                )
            )
        )
        return
    path = ROOT / "results" / "runs" / "synthetic" / args.run
    runner = Runner(fixture_source(), path, smoke=not args.full)
    print(json.dumps({"mode": args.mode, "stage": args.stage, **runner.run(args.stage)}))


if __name__ == "__main__":
    main()
