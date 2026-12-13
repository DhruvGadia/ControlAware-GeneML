"""Validate two synthetic benchmark logs and project a full serial run.

Use python -B -m src.project_cost trial_a trial_b. Reads only
synthetic JSONL logs. Projections are planning assumptions, never observations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from statistics import fmean

from .benchmark import OUT, WIDTH
from .checkpoints import checksum
from .pipeline import policies
from .schedules import ARMS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index_log(label):
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", label), "Invalid benchmark ID")
    with (OUT / (label + ".jsonl")).open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    require(
        rows and rows[0]["name"] == "start" and rows[-1]["name"] == "finish", "Incomplete benchmark"
    )
    start, end = rows[0], rows[-1]
    require(
        start["mode"] == "synthetic" and start["columns"] == WIDTH,
        "Expected a full-width synthetic benchmark",
    )
    times, sizes, digests, infeasible = {}, {}, {}, {}
    for row in rows[1:-1]:
        event = row["name"]
        job = row.get("job", row.get("arm", str(row.get("size", ""))))
        key = event, job
        if event == "sizes":
            k = row["phase"], job
            require(k not in sizes and row["bytes"] > 0, "Bad checkpoint size record")
            sizes[k] = row["bytes"]
        elif event == "infeasible":
            require(job not in infeasible and row["reason"], "Missing infeasibility reason")
            infeasible[job] = row["reason"]
        else:
            require(
                key not in times
                and all(math.isfinite(row[x]) and row[x] >= 0 for x in ("cpu", "wall")),
                f"Bad timing {key}",
            )
            times[key] = row
            if "hash" in row:
                require(re.fullmatch(r"[0-9a-f]{64}", row["hash"]), "Bad payload digest")
                digests[key] = row["hash"]
    jobs = {job for name, job in times if name == "model"}
    feasible = jobs - infeasible.keys()
    require(len(jobs) == 70 and infeasible.keys() <= jobs, "Missing or unrecognized jobs")
    expected = {("train", j) for j in jobs} | {("stability", s) for s in ("20", "24")}
    expected |= {(event, j) for event in ("calibrate", "evaluate") for j in feasible}
    require(sizes.keys() == expected and len(sizes) == end["saved"], "Incomplete store sample")
    payloads = {("model", j) for j in jobs} | {("stability_pair", s) for s in ("20", "24")}
    payloads |= {
        (event, j) for event in ("calibration", "prediction", "fold_metrics") for j in feasible
    }
    require(digests.keys() == payloads, "Missing or unexpected payload digest")
    required = payloads | {("prepare", a) for a in ("A-H", "B", "B-H14")} | {("fixture", "")}
    required |= {(prefix + event, j) for event, j in expected for prefix in ("read_", "store_")}
    require(times.keys() == required, "Missing, failed or unexpected benchmark event")
    measured = dict(
        label=label,
        fixture_seed=start["seed"],
        input_sha=end["input_sha"],
        split_sha=end["split_sha"],
        source_sha=checksum(start["environment"]["source"]),
        environment={k: v for k, v in start["environment"].items() if k != "source"},
        peak_MiB=max(r["peak_bytes"] for r in rows) / 2**20,
        free_disk_start_GiB=round(start["free_disk"] / 2**30, 3),
        elapsed_s=(
            datetime.fromisoformat(end["utc"]) - datetime.fromisoformat(start["utc"])
        ).total_seconds(),
        timed_wall_s=sum(r["wall"] for r in times.values()),
        timed_cpu_s=sum(r["cpu"] for r in times.values()),
        gzip_bytes=sum(sizes.values()),
        saved=len(sizes),
        infeasible=infeasible,
        models=len(jobs),
        feasible=len(feasible),
    )
    if start.get("fit_cache"):
        measured["fit_cache"] = True
    return times, sizes, digests, measured


def compare(a, b):
    _, x, u, left = a
    _, y, v, right = b
    mismatch = ["/".join(k) for k in sorted(u.keys() | v.keys()) if u.get(k) != v.get(k)]
    metadata = [
        k for k in ("fixture_seed", "input_sha", "split_sha", "infeasible") if left[k] != right[k]
    ]
    return dict(
        equivalent_sample=not (metadata or mismatch),
        metadata_differences=metadata,
        same_runtime_settings=left["environment"] == right["environment"],
        compared_by_event=dict(Counter(k for k, _ in u)),
        matching_payloads=sum(u[k] == v.get(k) for k in u),
        changed_or_missing_payloads=mismatch,
        gzip_lengths_equal=sum(x[k] == y.get(k) for k in x),
        gzip_length_delta_bytes=sum(y.values()) - sum(x.values()),
        length_note="Envelope contains source-dependent SHA-256 values. "
        "Compare canonical payload hashes, not gzip lengths.",
    )


def schedule():
    """Use the actual policy generator with nominal fit labels and fold sizes."""
    workload = Counter()
    count = Counter()
    summaries = set()
    for repeat in range(1, 6):
        for fold in range(1, 6):
            n_test = 10 + 2 * len(range(fold - 1, 98, 5))
            for draw in (1, 2):
                fit = f"r{repeat:02}_f{fold:02}_d{draw}"
                for arm in ARMS:
                    count["training_blocks"] += 1
                    for s in policies(fit, arm):
                        workload[arm, s] += 1
                        count["policies"] += 1
                        targets = (2,) if s.rank == 2 else (3, 2)
                        summaries.update((arm, s.label, rank) for rank in targets)
                        count["thresholds_if_feasible"] += len(targets)
                        count["prediction_rows_by_threshold_if_feasible"] += n_test * len(targets)
                        count["panel_rows_if_feasible"] += {
                            "chga": 1,
                            "single": 1,
                            "all_ridge": WIDTH,
                        }.get(s.method, s.k)
                count["stability_pairs"] += 2 * 20
    count["summary_groups"] = len(summaries)
    count["core_checkpoints"] = count["policies"] * 3 + count["stability_pairs"]
    require(
        count["policies"] == 47580 and count["stability_pairs"] == 2000,
        "The planned schedule has changed",
    )
    return workload, count


def proxy(arm, s, times, cached=False):
    """Prefer a directly timed variant. Average sampled random and pseudo keys."""
    if s.method in ("random", "pseudo"):
        replicates = 4 if s.method == "random" else 2
        return [f"{arm}/{s.method}-{i:03}" for i in range(1, replicates + 1)]
    base = f"{arm}/{s.method}"
    if cached and s.tie and s.method == "stability_pool":
        return [f"{arm}/m1-tie1"]
    if s.tie and ("model", base + "-tie1") in times:
        return [base + "-tie1"]
    if s.k != 10 and ("model", base + "-size5") in times:
        return [base + "-size5"]
    if s.rank == 2 and ("model", base + "-rank2") in times:
        return [base + "-rank2"]
    return [base]


def project(sample, workload, count):
    times, sizes, _, measured = sample
    wall, cpu, gzip_bytes, read_count = Counter(), Counter(), Counter(), Counter()
    fit_wall = Counter()
    # Individual short operations may consume zero reported CPU clock ticks.
    # Pool CPU/wall ratios across the whole operation class for projection.
    sample_wall, sample_cpu = Counter(), Counter()
    for (event, _), row in times.items():
        sample_wall[event] += row["wall"]
        sample_cpu[event] += row["cpu"]

    def add(group, event, jobs, multiplicity):
        duration = multiplicity * fmean(times[event, j]["wall"] for j in jobs)
        wall[group] += duration
        cpu[group] += duration * sample_cpu[event] / sample_wall[event]
        return duration

    def io(stage, jobs, n, reads, scale=1):
        add("write", "store_" + stage, jobs, n)
        add("read", "read_" + stage, jobs, n * reads)
        read_count[stage] += n * reads
        gzip_bytes[stage] += n * scale * fmean(sizes[stage, j] for j in jobs)

    mapping = {
        "A-H": "A-H",
        "A-independent": "A-H",
        "A-paired": "A-H",
        "B": "B",
        "B-H14": "B-H14",
        "B-H15": "B-H14",
    }
    for arm in mapping.values():
        add("prepare", "prepare", [arm], 50)
    for (arm, s), n in workload.items():
        a = mapping[arm]
        jobs = proxy(a, s, times, "fit_cache" in measured)
        fit_wall[s.method] += add("fits", "model", jobs, n * s.draws / 100)
        # Budget ordinary downstream work even for an infeasible fixture selector.
        if any(j in measured["infeasible"] for j in jobs):
            jobs = [a + "/pooled"]
        thresholds = 1 if s.rank == 2 else 2
        add("calibration", "calibration", jobs, n)
        add("evaluation", "prediction", jobs, n)
        add("fold_metrics", "fold_metrics", jobs, n * thresholds)
        size_scale = 2 if s.k == 20 else 1
        # One read for the phase seal, one per downstream scoring phase,
        # then one per threshold in the statistical summary.
        io("train", jobs, n, 3 + thresholds, size_scale)
        io("calibrate", jobs, n, 2 + thresholds)
        io("evaluate", jobs, n, 1 + thresholds, size_scale)
    for size in ("24", "20"):
        n = count["stability_pairs"] // 2
        add("pair_" + size, "stability_pair", [size], n)
        io("stability", [size], n, 2)

    # Explicit engineering allowances rather than estimates of biological effects.
    other_bytes = dict(
        filesystem_slack_and_events=count["core_checkpoints"] * (4096 + 512),
        summaries=count["summary_groups"] * 128 * 1024,
        tables=256
        * sum(
            count[k]
            for k in (
                "thresholds_if_feasible",
                "prediction_rows_by_threshold_if_feasible",
                "panel_rows_if_feasible",
            )
        ),
        figures_and_temporary=2**30,
    )
    hours = sum(wall.values()) / 3600
    space = (sum(gzip_bytes.values()) + sum(other_bytes.values())) / 2**30
    return dict(
        measured=measured,
        serial_component_hours=round(hours, 3),
        estimated_cpu_component_hours=round(sum(cpu.values()) / 3600, 3),
        projected_core_reads=read_count,
        wall_minutes_by_component={k: round(t / 60, 3) for k, t in wall.items()},
        fit_minutes_by_method={k: round(t / 60, 3) for k, t in fit_wall.most_common()},
        padded_wall_hours_1_25x_and_2x=[round(hours * x, 3) for x in (1.25, 2)],
        core_gzip_MiB={k: round(v / 2**20, 3) for k, v in gzip_bytes.items()},
        other_allowances_MiB={k: round(v / 2**20, 3) for k, v in other_bytes.items()},
        planning_GiB=round(space, 3),
        doubled_planning_GiB=round(2 * space, 3),
    )


NOTES = [
    "Synthetic single-process projections. Never use as biological results or confidence limits.",
    "A-H represents all A arms. B-H14 also represents B-H15. One fit, one pair per size.",
    "Use four random and two pseudo samples per arm. Use measured tie1/size5/rank2 when present, "
    "otherwise the base policy. For a cached run use M1-tie1 to approximate cached pooled "
    "stability re-ranking. M1 with 300 draws gets 3x fitting time.",
    "Assume every policy needs downstream work. Use pooled storage and downstream costs for "
    "infeasible selectors. Double train/evaluation compressed bytes for K=20.",
    "Calibration and prediction timings include extracting fresh reserved frames per policy. "
    "The runner reuses a frame within a block. Small reads may benefit from a warm disk cache.",
    "Both projections use the revised serial runner. Budget three train, two calibration, "
    "one evaluation and two stability reads, plus train, calibration and evaluation reads "
    "per threshold. Additional summary sealing and presentation costs are unmeasured.",
    "CPU projected with event-wide CPU/wall ratios due to timer quantization. Timed segments "
    "include fixture setup. Projections exclude fixture generation.",
    "Planning multipliers are scenarios for unmeasured summaries, bootstraps, exports, I/O, "
    "system load, solver variation and possible extra sensitivity runs. No upper bound.",
    "Assume 256 bytes per output row, 128 KiB per summary, 4 KiB slack and 512 event bytes "
    "per core file, 1 GiB for figures and temporary files. Excludes existing inputs.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    a, b = index_log(args.reference), index_log(args.candidate)
    check = compare(a, b)
    workload, count = schedule()
    report = dict(
        comparison=check,
        counts=count,
        reference=project(a, workload, count),
        candidate=project(b, workload, count),
        assumptions=NOTES,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if not check["equivalent_sample"]:
        raise SystemExit("Synthetic payloads differ. Inspect the reported keys.")


if __name__ == "__main__":
    main()
