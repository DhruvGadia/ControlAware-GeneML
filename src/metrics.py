"""Threshold calibration and evaluation. Pure computations on scores and donor-level calls.

All rates are proportions unless suffixed "_pp" (percentage points). Calibration
has no access to test data. Evaluation receives a numerical threshold and has no
access to the learner. No procedure in this module loads a biological dataset.
"""

import re
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import comb, fsum, isclose
from numbers import Integral

import numpy as np

SOURCES = ("H", "A")
GROUPS = ("T", *SOURCES)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _scores(values):
    array = np.asarray(values, dtype=float)
    _require(
        array.ndim == 1 and array.size and np.isfinite(array).all(),
        "Expected a nonempty vector of finite scores",
    )
    return array


def calibrate(scores, k=3):
    """Return the k-th smallest among exactly 20 reserved tumor logits.

    k=3 is primary. k=2 is the prespecified secondary check. Keep ties and all
    available numerical precision. A positive call includes equality.
    """
    vals = _scores(scores)
    _require(len(vals) == 20, "Calibration requires 20 reserved tumor scores")
    _require(isinstance(k, Integral) and k in (2, 3), "Expected k=3 or k=2")
    return float(np.partition(vals, k - 1)[k - 1])


def _id(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_people(people):
    for group in GROUPS:
        _require(people[group], "Missing evaluation tissue " + group)
    _require(people["T"] == people["A"], "Evaluation must preserve T/A pairs")
    _require(people["H"].isdisjoint(people["T"]), "Patient reused as healthy donor")


def _discrimination(t, c, td, cd):
    """Within-model ranks. Exactly tied tumor and control scores earn half credit."""
    wins = (t[:, None] > c).astype(float) + 0.5 * (t[:, None] == c)
    unrelated = td[:, None] != cd
    n_pairs = int(unrelated.sum())

    # A whole tie block contributes one precision and one recall value.
    scores = np.concatenate([t, c])
    order = np.argsort(-scores, kind="stable")
    stop = np.r_[scores[order][:-1] != scores[order][1:], True]
    tp = (order < len(t)).cumsum()[stop]
    seen = np.flatnonzero(stop) + 1
    sensitivity = tp / len(t)
    specificity = 1 - (seen - tp) / len(c)
    ap = float(np.dot(np.diff(np.r_[0.0, sensitivity]), tp / seen))

    # At identical sensitivity keep the first (highest) specificity. Insert
    # the 0.90 endpoint by interpolation before applying the trapezoid rule.
    sx, idx = np.unique(np.r_[0.0, sensitivity], return_index=True)
    sy = np.r_[1.0, specificity][idx]
    x = np.r_[0.9, sx[sx > 0.9]]
    y = np.interp(x, sx, sy)
    area = float(np.trapezoid(y, x) / (1.0 - x[0]))
    return {
        "auc": float(wins.mean()),
        "pairs": int(wins.size),
        "auc_unpaired": float(wins[unrelated].mean()) if n_pairs else None,
        "pairs_unpaired": n_pairs,
        "ap": ap,
        "pauc": area,
        "prevalence": len(t) / len(scores),
    }


def _summary(positives):
    sp = {g: 1 - positives[g] for g in SOURCES}
    gap = abs(sp["H"] - sp["A"])
    return {
        "sensitivity": positives["T"],
        "specificity": sp,
        "false_positive_rate": {g: positives[g] for g in SOURCES},
        "worst_specificity": min(sp.values()),
        "specificity_gap": gap,
        "limiting_source": "tie" if gap < 1e-14 else min(sp, key=sp.get),
    }


def evaluate(scores, tissue, donors, threshold):
    """Evaluate a fixed score rule in one paired test fold, preserving row order."""
    vals = _scores(scores)
    _require(np.isscalar(threshold) and np.isfinite(float(threshold)), "Invalid cutoff")
    threshold = float(threshold)
    labels, ids = tuple(tissue), tuple(donors)
    _require(len(vals) == len(labels) == len(ids), "Evaluation vector lengths differ")
    _require(
        all(_id(i) for i in ids) and set(labels) == set(GROUPS),
        "Require valid donor IDs and tissues T, H, A",
    )
    _require(len(set(zip(ids, labels))) == len(ids), "Duplicate specimen in fold")
    groups = {g: np.asarray(labels) == g for g in GROUPS}
    people = np.asarray(ids)
    _validate_people({g: set(people[mask]) for g, mask in groups.items()})
    calls = (vals >= threshold).astype(int)
    positive = {g: float(calls[idx].mean()) for g, idx in groups.items()}
    t = groups["T"]
    return {
        **_summary(positive),
        "threshold": threshold,
        "calls": calls.tolist(),
        "counts": {g: int(idx.sum()) for g, idx in groups.items()},
        "positive_calls": {g: int(calls[idx].sum()) for g, idx in groups.items()},
        "threshold_ties": {g: int((vals[idx] == threshold).sum()) for g, idx in groups.items()},
        "discrimination": {
            g: _discrimination(vals[t], vals[groups[g]], people[t], people[groups[g]])
            for g in SOURCES
        },
    }


def discrimination_summary(fold_metrics):
    """Weight AUC by comparable pairs, AP and partial area by test tumors."""
    folds = list(fold_metrics)
    _require(folds, "No fold metrics")
    result = {}
    for g in SOURCES:
        stats = [f["discrimination"][g] for f in folds]
        result[g] = {}
        for field in ("auc", "auc_unpaired", "ap", "pauc"):
            weight_key = {"auc": "pairs", "auc_unpaired": "pairs_unpaired"}.get(field)
            weights = (
                [s[weight_key] for s in stats] if weight_key else [f["counts"]["T"] for f in folds]
            )
            vals = [s[field] for s in stats]
            total = sum(weights)
            val = fsum(w * v for w, v in zip(weights, vals) if w)
            result[g][field] = {
                "weighted_mean": val / total if total else None,
                "weight": total,
                "by_fold": vals,
            }
        result[g]["prevalence_by_fold"] = [s["prevalence"] for s in stats]
    return result


def _index(rows):
    """One binary call per (fit, tissue, donor). Reject partial pairs and reuse."""
    indexed = {}
    by_fit = defaultdict(lambda: defaultdict(set))
    all_people = defaultdict(set)
    for row in rows:
        fit, group, donor, call = (row[k] for k in ("fit_id", "tissue", "donor_id", "call"))
        _require(_id(fit) and _id(donor) and group in GROUPS, "Invalid call identifier")
        _require(isinstance(call, Integral) and call in (0, 1), "Call must be binary")
        key = (fit, group, donor)
        _require(key not in indexed, "Duplicate (fit, tissue, donor)")
        indexed[key] = int(call)
        by_fit[fit][group].add(donor)
        all_people[group].add(donor)
    _validate_people(all_people)
    for people in by_fit.values():
        _validate_people(people)
    return indexed


def _donor_means(index):
    values = defaultdict(list)
    for (_, group, donor), call in index.items():
        values[group, donor].append(call)
    by_group = {g: {} for g in GROUPS}
    for (group, donor), calls in sorted(values.items()):
        by_group[group][donor] = sum(calls) / len(calls)
    return {g: np.array(list(v.values())) for g, v in by_group.items()}


def _pass(fit):
    parsed = re.fullmatch(r"(r\d+)_f\d+_(d\d+)", fit)
    return "_".join(parsed.groups()) if parsed else fit


def _block_metrics(blocks):
    summaries = {}
    for block, rows in sorted(blocks.items()):
        means = _donor_means(rows)
        rate = _summary({g: float(v.mean()) for g, v in means.items()})
        rate["errors"] = {
            g: sum(y != int(g == "T") for (_, c, _), y in rows.items() if c == g) for g in GROUPS
        }
        rate["counts"] = {g: len(v) for g, v in means.items()}
        summaries[block] = rate
    return summaries


@lru_cache(maxsize=512)
def _binomial_lower(x, n):
    """One side of the two-sided 95% Clopper-Pearson interval for small samples."""
    if x == 0:
        return 0.0
    terms = [(k, comb(n, k)) for k in range(x, n + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(55):
        mid = (lo + hi) / 2
        tail = fsum(c * mid**k * (1 - mid) ** (n - k) for k, c in terms)
        if tail < 0.025:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _policy(index, means):
    by_fit, by_pass = defaultdict(dict), defaultdict(dict)
    for key, call in index.items():
        by_fit[key[0]][key] = call
        by_pass[_pass(key[0])][key] = call
    # A repeated person is valid across passes, never across folds of one pass.
    # Otherwise _block_metrics would count two errors against one donor.
    for name, rows in by_pass.items():
        _require(
            len(rows) == len({(g, d) for _, g, d in rows}),
            "Repeated donor/tissue across folds of pass " + name,
        )
    fold = _block_metrics(by_fit)
    passes = _block_metrics(by_pass)
    counts = Counter((g, d) for _, g, d in index)
    complete = all(len(v) == sum(len(t) for t in means.values()) for v in by_pass.values())
    if complete:
        # Scale illustration only. Overlapping fitted models induce dependence.
        # Do not feed these binomial ranges to any decision or bootstrap.
        for entry in passes.values():
            example = {}
            for g in GROUPS:
                x, n = entry["errors"][g], entry["counts"][g]
                example[g] = [_binomial_lower(x, n), 1.0 - _binomial_lower(n - x, n)]
            entry["illustrative_independent_error_limits_95"] = example
    return {
        **_summary({g: float(v.mean()) for g, v in means.items()}),
        "donors": {g: len(v) for g, v in means.items()},
        "test_appearances": [min(counts.values()), max(counts.values())],
        "all_passes_cover_observed_donors_once": complete,
        "by_fit": fold,
        "by_pass": passes,
        "mean_fit_minimum": fsum(b["worst_specificity"] for b in fold.values()) / len(fold),
        "mean_pass_minimum": fsum(b["worst_specificity"] for b in passes.values()) / len(passes),
        "limiting_source_counts": dict(Counter(b["limiting_source"] for b in fold.values())),
    }


def aggregate(rows):
    """Average calls within donor first. Take the minimum after averaging by tissue.

    Each row has fit_id, donor_id, tissue and call for a single policy. The caller
    must check coverage against the frozen schedule before interpreting a result.
    """
    index = _index(rows)
    return _policy(index, _donor_means(index))


def _stream(key, name, n):
    seed = int.from_bytes(sha256(f"{key}/{name}".encode()).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed)).integers(0, n, size=n)


def _interval(values, alpha):
    return np.quantile(values, [alpha / 2, 1 - alpha / 2], method="linear").tolist()


def _bootstrap(a, b, experiment, keys):
    """Resample people, retaining every linked call across tissue and policy."""
    _require(
        all(_id(k) for k in keys) and len(keys) == len(set(keys)),
        "Expected distinct nonempty bootstrap keys",
    )
    arrays = {"T": [], "H": [], "A": []}
    for key in keys:
        pt = _stream(key, "patient", len(a["T"]))
        h = _stream(key, "healthy", len(a["H"]))
        for g, sample in (("T", pt), ("A", pt), ("H", h)):
            arrays[g].append((a[g][sample].mean(), b[g][sample].mean()))
    sensitivity = np.asarray(arrays["T"])
    sp = {g: 1 - np.asarray(arrays[g]) for g in SOURCES}
    minimum = np.minimum(sp["H"], sp["A"])
    delta = minimum[:, 0] - minimum[:, 1] if experiment == "B" else sp["A"][:, 1] - sp["A"][:, 0]
    draws = {"delta": delta, "sensitivity": sensitivity[:, 0] - sensitivity[:, 1]}
    for g in SOURCES:
        draws[g] = sp[g][:, 0] - sp[g][:, 1]
    result = {
        "replicates": len(keys),
        "coverage": 0.95,
        "delta_interval": _interval(delta, 0.05),
        "delta_interval_pp": _interval(delta * 100, 0.05),
        "sensitivity_interval": _interval(draws["sensitivity"], 0.05),
        "specificity_intervals": {g: _interval(draws[g], 0.05) for g in SOURCES},
        "degenerate_statistics": [
            name for name, values in draws.items() if np.ptp(values) <= 1e-14
        ],
        "conditional_on_stored_predictions": True,
    }
    if experiment == "B":
        # Propagate a rectangle of four 98.75% source intervals. The two
        # competing methods need not share a limiting control source.
        marginals = {}
        for i, side in enumerate(("left", "right")):
            marginals[side] = {g: _interval(sp[g][:, i], 0.0125) for g in SOURCES}
            for g in SOURCES:
                if np.ptp(sp[g][:, i]) <= 1e-14:
                    result["degenerate_statistics"].append(side + "_" + g)
        left, right = marginals["left"], marginals["right"]
        result["marginal_specificity_intervals"] = marginals
        result["nominal_draws_per_marginal_tail"] = len(keys) * 0.00625
        result["source_bound"] = [
            min(v[0] for v in left.values()) - min(v[1] for v in right.values()),
            min(v[1] for v in left.values()) - min(v[0] for v in right.values()),
        ]
    return result


def contrast(left, right, experiment, bootstrap_keys=()):
    """A compares patient-margin FPR. B compares worse-source specificity.

    Left is A-H or M2 respectively. Supply the ordered, frozen donor bootstrap
    keys for conditional intervals. A subset of keys is for software tests only.
    """
    _require(experiment in ("A", "B"), "Expected experiment A or B")
    a, b = _index(left), _index(right)
    _require(a.keys() == b.keys(), "Unpaired policy evaluation records")
    ma, mb = _donor_means(a), _donor_means(b)
    l, r = _policy(a, ma), _policy(b, mb)
    only_left = _donor_means({key: a[key] > b[key] for key in a})
    only_right = _donor_means({key: a[key] < b[key] for key in a})
    sp_changes = {g: l["specificity"][g] - r["specificity"][g] for g in SOURCES}
    delta = (
        l["worst_specificity"] - r["worst_specificity"]
        if experiment == "B"
        else l["false_positive_rate"]["A"] - r["false_positive_rate"]["A"]
    )
    discordance = {
        g: {"left_only": float(only_left[g].mean()), "right_only": float(only_right[g].mean())}
        for g in GROUPS
    }
    if experiment == "A":
        d = discordance["A"]
        _require(
            isclose(delta, d["left_only"] - d["right_only"], abs_tol=1e-14),
            "Discordance identity failed",
        )
    transitions = Counter()
    for fit, block in l["by_fit"].items():
        transitions[block["limiting_source"] + "->" + r["by_fit"][fit]["limiting_source"]] += 1
    keys = tuple(bootstrap_keys)
    intervals = _bootstrap(ma, mb, experiment, keys) if keys else None
    output = {
        "experiment": experiment,
        "left": l,
        "right": r,
        "delta": delta,
        "delta_pp": 100 * delta,
        "sensitivity_change": l["sensitivity"] - r["sensitivity"],
        "specificity_change": sp_changes,
        "discordance": discordance,
        "limiting_source_transitions": dict(transitions),
        "limiting_source_switches": transitions["A->H"] + transitions["H->A"],
        "bootstrap": intervals,
    }
    if experiment == "B":
        # Numerical flags only. They cannot establish practical importance,
        # rule out sparse-data bias or automatically endorse a selector.
        output["margin_checks"] = {
            "point_gain_at_least_5pp": delta >= 0.05 - 1e-14,
            "point_loss_over_5pp": {g: sp_changes[g] < -0.05 - 1e-14 for g in SOURCES},
        }
        if intervals:
            output["margin_checks"].update(
                {
                    "positive_lower_bound": intervals["delta_interval"][0] > 1e-14,
                    "positive_source_bound": intervals["source_bound"][0] > 1e-14,
                    "sensitivity_lower_above_minus_5pp": intervals["sensitivity_interval"][0]
                    > -0.05 + 1e-14,
                    "source_loss_over_5pp_possible": {
                        g: intervals["specificity_intervals"][g][0] < -0.05 - 1e-14 for g in SOURCES
                    },
                }
            )
    return output


def stability(panels, p):
    """Pairwise Jaccard overlap and equal-size chance-adjusted stability.

    Frequencies for never-selected genes are implicitly zero. p is the fixed
    annotation universe, including unavailable genes. Variable panel sizes,
    one run, or selecting every gene leave chance-adjustment undefined.
    """
    _require(isinstance(p, Integral) and p > 0, "Invalid gene universe size")
    p = int(p)
    subsets = []
    for panel in panels:
        ids = tuple(panel)
        _require(
            ids and all(_id(g) for g in ids) and len(ids) == len(set(ids)),
            "Expected a nonempty panel of distinct gene IDs",
        )
        subsets.append(set(ids))
    n = len(subsets)
    _require(n, "No panels")
    counts = Counter(g for s in subsets for g in s)
    _require(len(counts) <= p, "Gene union exceeds universe")
    frequency = {str(g): counts[g] / n for g in sorted(counts)}
    sizes = list(map(len, subsets))
    overlap = [len(a & b) / len(a | b) for a, b in combinations(subsets, 2)]
    adjusted = None
    if n > 1 and len(set(sizes)) == 1 and sizes[0] < p:
        q = sizes[0] / p
        variance = fsum(f * (1 - f) for f in frequency.values()) * n / (n - 1) / p
        adjusted = 1 - variance / (q * (1 - q))
    return {
        "sizes": sizes,
        "frequency": frequency,
        "chance_adjusted": adjusted,
        "jaccard": overlap,
        "mean_jaccard": fsum(overlap) / len(overlap) if overlap else None,
    }
