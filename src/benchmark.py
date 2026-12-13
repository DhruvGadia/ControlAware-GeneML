"""Synthetic resource benchmark. This command has NO biological input parameter."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from . import metrics, pipeline
from .checkpoints import Store, checksum, runtime
from .design import ExpressionSource, sha
from .fixtures import fixture_design
from .guards import ROOT
from .schedules import synthetic_ids
from .selectors import Infeasible

OUT = ROOT / "results" / "benchmarks"
WIDTH = 19040


def memory():
    """Bytes. Process high-water mark is cumulative, not an allocation delta."""
    if os.name == "nt":
        from ctypes import wintypes as wt

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak",
                    "working",
                    "peak_page",
                    "page",
                    "peak_nonpage",
                    "nonpage",
                    "pf",
                    "peak_pf",
                )
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wt.HANDLE
        check = ctypes.windll.psapi.GetProcessMemoryInfo
        check.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
        if not check(current(), ctypes.byref(c), c.cb):
            raise ctypes.WinError()
        m = (ctypes.c_uint64 * 8)()
        m[0] = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise ctypes.WinError()
        return dict(peak_bytes=c.peak, working_bytes=c.working, total_ram=m[1], available_ram=m[2])
    import resource

    return dict(
        peak_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024)
    )


def workload(seed):
    d = fixture_design()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((246, WIDTH))
    # Moderately correlated features. Shared random factors carry no tissue information.
    x += rng.standard_normal((246, 1904))[:, np.arange(WIDTH) // 10] * 0.5
    x[:, ::250] = np.round(x[:, ::250], 1)
    genes = ["1113"] + [f"fake-{i:05d}" for i in range(1, WIDTH)]
    index = synthetic_ids()
    return ExpressionSource(
        d, pd.DataFrame(x, index=index, columns=genes), "synthetic", sha(x.tobytes())
    )


def run(label, seed=934, *, use_cache=True):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", label):
        raise ValueError("Use a new short benchmark ID")
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / (label + ".jsonl")
    env = runtime()
    with path.open("x", encoding="utf8") as log:

        def record(**row):
            row.update(utc=datetime.now(timezone.utc).isoformat(), **memory())
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=log, flush=True)

        def measure(name, call, **metadata):
            wall, cpu = perf_counter(), process_time()
            result = call()
            duration, compute = perf_counter() - wall, process_time() - cpu
            if isinstance(result, dict):
                metadata["hash"] = checksum(result)
            record(name=name, wall=duration, cpu=compute, **metadata)
            return result

        record(
            name="start",
            seed=seed,
            columns=WIDTH,
            mode="synthetic",
            environment=env,
            fit_cache=use_cache,
            logical_cpus=os.cpu_count(),
            free_disk=shutil.disk_usage(OUT).free,
        )
        source = measure("fixture", lambda: workload(seed))
        d = source.design
        fit = d.fits[0]
        print("Synthetic workload", label, fit, WIDTH, flush=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            store = Store(
                Path(tmp) / "synthetic",
                dict(scope="numerical fixture", seed=seed, code=env["source"]),
            )

            def saved(phase, key, produce, parents=()):
                name = phase + "/" + key
                v, h = measure(
                    "store_" + phase, lambda: store.step(name, produce, parents), job=key
                )
                record(name="sizes", phase=phase, job=key, bytes=store.file(name).stat().st_size)
                _, r = measure("read_" + phase, lambda: store.get(name, parents), job=key)
                if h != r:
                    raise ValueError("Round trip failed")
                return h

            jobs = []
            for a in ("A-H", "B", "B-H14"):
                train = measure("prepare", lambda: source.fit_input(fit, a), arm=a)
                if train.raw.shape[1] != WIDTH:
                    raise ValueError("Unexpected benchmark width")
                # The same fixture can be measured with and without fit-local reuse.
                cache = pipeline.FitCache(train) if use_cache else None
                methods = pipeline.A_METHODS if a == "A-H" else pipeline.B_METHODS
                specs = [pipeline.Spec(m) for m in methods]
                specs.extend(pipeline.Spec("random", replicate=i) for i in range(1, 5))
                if a != "A-H":
                    specs.extend(pipeline.Spec("pseudo", replicate=i) for i in (1, 2))
                    specs.extend(
                        pipeline.Spec(m, tie=1) for m in ("m2", "m1", "stability_min", "ridge")
                    )
                    specs.extend(pipeline.Spec(m, k=5) for m in ("m1", "reversed"))
                    specs.append(pipeline.Spec("m2", rank=2))
                for s in specs:
                    job = a + "/" + s.label

                    def compute():
                        try:
                            kw = {} if cache is None else {"cache": cache}
                            return pipeline.train_model(d, train, s, **kw)
                        except Infeasible as error:
                            if s.method not in ("intersection", "gradient", "elastic"):
                                raise
                            return dict(infeasible=str(error))

                    model = measure("model", compute, job=job)
                    h = saved("train", job, lambda: model)
                    if "infeasible" in model:
                        record(name="infeasible", job=job, reason=model["infeasible"])
                    else:
                        jobs.append((a, job, model, h))
                if a == "B":
                    for size in (24, 20):
                        pair = measure(
                            "stability_pair",
                            lambda: pipeline.stability_pair(d, train, size, 1),
                            size=size,
                        )
                        saved("stability", str(size), lambda: pair)
                print("Completed synthetic fitting sample", a, flush=True)
                train = cache = None
                gc.collect()
            # Even on fixtures, finish all fits before computing cutoffs and calls.
            pending = []
            for a, job, model, h in jobs:
                role = d.role(fit, a, "calibration")
                cut = measure(
                    "calibration",
                    lambda: pipeline.calibrate_model(
                        d, model, role, source.reserved(role, role.role)
                    ),
                    job=job,
                )
                ch = saved("calibrate", job, lambda: cut, [h])
                pending.append((a, job, model, cut, h, ch))
            predictions = []
            for a, job, model, cut, h, ch in pending:
                role = d.role(fit, a, "test")
                ev = measure(
                    "prediction",
                    lambda: pipeline.evaluate_model(
                        d, model, cut, role, source.reserved(role, role.role)
                    ),
                    job=job,
                )
                saved("evaluate", job, lambda: ev, [h, ch])
                predictions.append((job, ev))
            for job, ev in predictions:
                measure(
                    "fold_metrics",
                    lambda: metrics.evaluate(
                        ev["scores"],
                        ev["tissue"],
                        ev["donors"],
                        next(iter(ev["thresholds"].values())),
                    ),
                    job=job,
                )
            record(
                name="finish",
                saved=store.written,
                input_sha=source.fingerprint,
                split_sha=d.fingerprint,
            )
        print("Timing and digests only", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--seed", type=int, default=934)
    parser.add_argument(
        "--no-fit-cache", action="store_true", help="Recompute per-policy fitting summaries."
    )
    opts = parser.parse_args()
    run(opts.label, opts.seed, use_cache=not opts.no_fit_cache)
