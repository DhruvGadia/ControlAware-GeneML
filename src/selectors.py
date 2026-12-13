"""Training-only feature filters. No data readers or I/O.

Call select() with the imputed *unstandardized* fitting matrix, row tissues and
aligned stable IDs. The caller supplies donor-checked schedules. The returned
indices refer to these exact columns. A selected sign describes a marginal
contrast, independent of any downstream coefficient.
"""

from functools import lru_cache
from hashlib import sha256

import numpy as np

from . import m2


class Infeasible(ValueError):
    """The specified selection rule lacks enough donors or qualifying genes."""


RANK_RULES = {
    "m2": ("exact", "m2"),
    "reversed": ("exact", "reversed"),
    "weighted_pool": ("exact", "pooled"),
    "single_cutoff": ("single", "m2"),
    "uniform_all": ("all", "m2"),
    "uniform_all_rev": ("all", "reversed"),
    "uniform_tail": ("tail", "m2"),
    "uniform_tail_rev": ("tail", "reversed"),
}
STABILITY = frozenset(("m1", "stability_pool", "stability_min"))


@lru_cache(maxsize=100_000)
def _key(seed, gene):
    return sha256(f"{seed}/{gene}".encode("utf-8")).digest()


def _top(scores, genes, k, seed):
    """Avoid a Python sort of the entire array for each M1 shortlist."""
    values = np.round(scores, 12)
    bound = np.partition(values, len(values) - k)[len(values) - k]
    above = np.flatnonzero(values > bound)
    tied = np.flatnonzero(values == bound)
    need = k - len(above)
    order = sorted(tied, key=lambda j: (_key(seed, genes[j]), genes[j]))
    top = sorted(above, key=lambda j: (-values[j], _key(seed, genes[j]), genes[j]))
    return [int(j) for j in top + order[:need]]


def ranked(scores, genes, k, seed="20261212"):
    """Rank decreasing 12-decimal scores, then increasing SHA-256(seed/ID)."""
    genes = tuple(str(g) for g in genes)
    values = np.asarray(scores, dtype=float)
    if len(set(genes)) != len(genes) or any(not name for name in genes):
        raise ValueError("Expected unique nonempty gene identifiers")
    if values.shape != (len(genes),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite score per gene")
    if type(k) is not int or k < 1:
        raise ValueError("Panel size must be a positive integer")
    if len(genes) < k:
        raise Infeasible(f"Only {len(genes)} candidates for a panel of {k}")
    return _top(values, genes, k, str(seed))


def _groups(X, tissue, both):
    x, y = np.asarray(X, dtype=float), np.asarray(tissue)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Expected a finite training matrix and one tissue per row")
    if not set(y.tolist()) <= {"T", "H", "A"}:
        raise ValueError("Unknown fitting tissue")
    t, h, a = (x[y == c] for c in ("T", "H", "A"))
    if len(t) < 2 or len(h) + len(a) < 2 or (both and min(len(h), len(a)) < 2):
        raise Infeasible("Insufficient fitting tissues for the requested selector")
    return t, h, a


def _effects(*groups):
    """Common pooled within-group sample SD, with the fixed scale floor."""
    delta, zero = m2.mean_contrasts(*groups)
    variances = [np.var(x, axis=0, ddof=1) * (len(x) - 1) for x in groups]
    scale = np.sqrt(sum(variances) / sum(len(x) - 1 for x in groups))
    scale[zero] = 0
    return delta / np.maximum(scale, 1e-8), zero & (delta != 0).any(axis=0)


def _zero_spread(t, h, a):
    """Detect nonzero contrasts with zero common within-tissue scale."""
    same = np.logical_and.reduce([g.min(axis=0) == g.max(axis=0) for g in (t, h, a)])
    return same & ((t[0] != h[0]) | (t[0] != a[0]))


def _auc(t, c):
    """Pairwise empirical AUC for both directions, with half credit on equality."""
    twice = np.zeros(t.shape[1], dtype=np.int64)
    for row in t:
        twice += (row > c).sum(axis=0) + (row >= c).sum(axis=0)
    denom = 2 * len(c) * len(t)
    return np.stack((twice, denom - twice)) / denom


def _shortlist(d, genes, seed):
    selected = _top(np.abs(d), genes, min(len(genes), 50), seed)
    flags = np.zeros((2, len(genes)), dtype=bool)
    flags[0, selected] = d[selected] > 0
    flags[1, selected] = d[selected] < 0
    return flags


@lru_cache(maxsize=100)
def _random_order(genes, seed):
    """The hash ordering depends only on the scheduled key and ordered IDs."""
    order = sorted(range(len(genes)), key=lambda j: (_key(seed, genes[j]), genes[j]))
    scores = np.empty(len(genes), dtype=float)
    scores[order] = np.arange(len(genes), 0, -1)
    scores.setflags(write=False)
    return scores


def _ballots(d, genes, seeds):
    """Membership changes across seeds only for split ties at the shortlist edge."""
    k = min(len(genes), 50)
    values = np.round(np.abs(d), 12)
    bound = np.partition(values, len(values) - k)[len(values) - k]
    fixed, ties = np.flatnonzero(values > bound), np.flatnonzero(values == bound)
    need = k - len(fixed)

    def ballot(key):
        edge = (
            ties
            if need == len(ties)
            else sorted(ties, key=lambda j: (_key(key, genes[j]), genes[j]))[:need]
        )
        chosen = np.concatenate((fixed, edge))
        return chosen[d[chosen] > 0], chosen[d[chosen] < 0]

    if len(ties) == need:
        return [ballot(seeds[0])] * len(seeds)
    return [ballot(key) for key in seeds]


def _votes(pooled, genes, draws, seeds, multiplicity):
    if draws is None:
        raise ValueError("Stability requires scheduled training draws")
    n = 0
    p = len(genes)
    keys = ("pooled",) if pooled else ("joint", "H", "A")
    counts = {key: {label: np.zeros((2, p), dtype=int) for label in keys} for key in seeds}
    available = np.zeros(p, dtype=int)
    flagged = np.zeros(p, dtype=int)
    for x, tissue, columns in draws:
        n += multiplicity
        idx = np.asarray(columns)
        if (
            idx.ndim != 1
            or len(idx) != np.shape(x)[1]
            or (
                len(idx)
                and (
                    idx.dtype.kind not in "iu"
                    or idx.min() < 0
                    or idx.max() >= p
                    or len(np.unique(idx)) != len(idx)
                )
            )
        ):
            raise ValueError("Bad mapping of subdraw columns into the parent universe")
        t, h, a = _groups(x, tissue, True)
        # Missing or constant genes receive no vote, but the draw remains in n.
        if not len(idx):
            continue
        varied = np.ptp(np.asarray(x, dtype=float), axis=0) > 0
        if not varied.any():
            continue
        if not varied.all():
            idx = idx[varied]
            t, h, a = t[:, varied], h[:, varied], a[:, varied]
        local = (
            genes
            if len(idx) == p and np.array_equal(idx, np.arange(p))
            else tuple(genes[j] for j in idx)
        )
        available[idx] += multiplicity
        if pooled:
            effects, zero = _effects(t, np.vstack((h, a)))
            for key, pair in zip(seeds, _ballots(effects[0], local, seeds), strict=True):
                for direction, indices in enumerate(pair):
                    counts[key]["pooled"][direction, idx[indices]] += multiplicity
        else:
            (dh, da), zero = _effects(t, h, a)
            for key, hs, aa in zip(
                seeds, _ballots(dh, local, seeds), _ballots(da, local, seeds), strict=True
            ):
                for direction in range(2):
                    ih, ia = hs[direction], aa[direction]
                    both = np.intersect1d(ih, ia, assume_unique=True)
                    for name, indices in (("H", ih), ("A", ia), ("joint", both)):
                        counts[key][name][direction, idx[indices]] += multiplicity
        flagged[idx] += zero * multiplicity
    if not n:
        raise Infeasible("No fitting draws")
    return counts, available, n, flagged


def _stability(method, genes, draws, seed, fallback, shared=None, multiplicity=1):
    pooled = method == "stability_pool"
    key = ("votes", pooled)
    if shared is None:
        votes, available, n, flagged = _votes(pooled, genes, draws, (seed,), multiplicity)
    else:
        if key not in shared:
            shared[key] = _votes(pooled, genes, draws, shared["seeds"], multiplicity)
        votes, available, n, flagged = shared[key]
    reports = votes[seed]
    if method == "stability_min":
        counts = np.minimum(reports["H"], reports["A"])
    else:
        counts = reports["pooled" if pooled else "joint"]
    scores, signs = m2.best_direction(counts / n, fallback)
    return scores, signs, reports, available, n, flagged


def select(
    method,
    X,
    tissue,
    genes,
    *,
    k=10,
    seed="20261212",
    cutoff_rank=3,
    draws=None,
    random_seed=None,
    _shared=None,
    _multiplicity=1,
):
    """Select k columns from one already screened fitting set.

    For M1 and stability variants, draws yields tuples of subdraw training
    matrices, subdraw tissues and integer indices into the parent columns.
    The caller must verify scheduled membership and recompute training-only
    imputation per subdraw. The denominator counts every supplied draw.
    For a random panel provide the separate frozen key as random_seed.
    """
    genes = tuple(str(g) for g in genes)
    seed = str(seed)
    t, h, a = _groups(X, tissue, method not in ("pooled", "random"))
    if len(genes) != t.shape[1] or len(set(genes)) != len(genes) or not all(genes):
        raise ValueError("Need one unique nonempty stable identifier per fitting column")
    if type(k) is not int or k < 1:
        raise ValueError("Invalid panel size")
    if len(genes) < k:
        raise Infeasible(f"Only {len(genes)} fitting genes for {k} slots")
    if _shared is not None and "pooled" in _shared:
        pooled_effect, zero = _shared["pooled"]
    else:
        pooled_effect, zero = _effects(t, np.vstack((h, a)))
        if _shared is not None:
            _shared["pooled"] = pooled_effect, zero
    if (
        len(a)
        and len(h)
        and method not in ("pooled", "stability_pool", "signed_min", "intersection", "gradient")
    ):
        if _shared is not None and "zero" in _shared:
            zero = _shared["zero"]
        else:
            zero = _zero_spread(t, h, a)
            if _shared is not None:
                _shared["zero"] = zero
    fallback = np.where(pooled_effect[0] < 0, -1, 1)
    details = {}
    allowed = np.ones(len(genes), dtype=bool)
    if method == "pooled":
        scores, signs = np.abs(pooled_effect[0]), fallback
    elif method in ("signed_min", "intersection", "gradient"):
        (dh, da), zero = _effects(t, h, a)
        scores, signs = m2.best_direction([np.minimum(dh, da), np.minimum(-dh, -da)], fallback)
        if method == "gradient":
            ah, _ = m2.mean_contrasts(a, h)
            allowed = (da > 0) & (ah[0] > 0)
            scores, signs = np.minimum(dh, da), np.ones(len(genes), dtype=int)
        elif method == "intersection":
            allowed = (_shortlist(dh, genes, seed) & _shortlist(da, genes, seed)).any(axis=0)
    elif method == "min_auc":
        auc_h, auc_a = _auc(t, h), _auc(t, a)
        scores, signs = m2.best_direction(np.minimum(auc_h, auc_a), fallback)
    elif method in STABILITY:
        scores, signs, reports, available, n, flagged = _stability(
            method, genes, draws, seed, fallback, _shared, _multiplicity
        )
    elif method in RANK_RULES:
        weight, rule = RANK_RULES[method]
        if weight == "exact" and len(t) < 20:
            raise Infeasible("The 20-tumor hypothetical subset cannot be formed from fitting rows")
        key = ("curve", weight, cutoff_rank)
        if _shared is not None and key in _shared:
            curves = _shared[key]
        else:
            curves = m2.score(t, h, a, cutoff_rank=cutoff_rank, weighting=weight)
            if _shared is not None and weight == "exact":
                _shared[key] = curves
        scores, signs = curves.best(rule)
    elif method == "random":
        if random_seed is None or not str(random_seed):
            raise ValueError("Random panel requires its own scheduled seed")
        scores = _random_order(genes, str(random_seed))
        signs = fallback
        details.update(
            random_seed=str(random_seed), score_meaning="descending rank of hashed panel key"
        )
    else:
        raise ValueError(f"Unknown univariate method {method!r}")

    pool = np.flatnonzero(allowed)
    if len(pool) < k:
        raise Infeasible(f"{method} produced {len(pool)} eligible genes for {k} slots")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite selection score")
    choice = (
        _top(scores, genes, k, seed)
        if len(pool) == len(genes)
        else _top(scores[pool], tuple(genes[j] for j in pool), k, seed)
    )
    selected = pool[choice]
    boundary = np.round(scores[pool], 12) == np.round(scores[selected[-1]], 12)
    details.update(
        n_candidates=len(pool),
        boundary_tie_count=int(boundary.sum()),
        boundary_tie_split=bool(boundary.sum() > boundary[choice].sum()),
        zero_within_scale_count=int(zero.sum()),
        selected_zero_within_scale=[genes[j] for j in selected if zero[j]],
    )
    if method in RANK_RULES:
        details.update(
            weighting=weight,
            order=rule,
            curves={genes[j]: curves.audit(j, t, h, a) for j in selected},
        )
    elif method in STABILITY:
        details.update(
            draws=n,
            signed_vote_order=[1, -1],
            votes={key: arr[:, selected].T.tolist() for key, arr in reports.items()},
            available_draws=available[selected].tolist(),
            zero_scale_draws=flagged[selected].tolist(),
            supported_genes=int((scores > 0).sum()),
            zero_vote_fills=[genes[j] for j in selected if scores[j] == 0],
        )
    elif method == "min_auc":
        details.update(auc_H=auc_h[:, selected].T.tolist(), auc_A=auc_a[:, selected].T.tolist())
    elif method in ("signed_min", "intersection", "gradient"):
        details.update(dH=dh[selected].tolist(), dA=da[selected].tolist())
    return dict(
        indices=selected.tolist(),
        scores=scores[selected].tolist(),
        signs=signs[selected].tolist(),
        diagnostics=details,
    )
