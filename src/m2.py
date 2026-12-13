"""M2 common-threshold gene scores and matched order-of-operations controls.

Only fitting rows belong in these functions. Rows represent specimens and columns
represent aligned genes. The public score function has no interface for separate
calibration or test data, labels, learned coefficients, or files.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import comb, lcm

import numpy as np

from .m2_math import rank_weights


def mean_contrasts(first, *others):
    """Return raw first-minus-other mean differences and zero within-group spread.

    Unequal row counts and summation order can give a spurious sign even when
    the means are exactly equal. A conservative roundoff bound selects only
    uncertain comparisons for exact arithmetic on the input binary floats.
    The bound never serves as a scientific threshold for a zero effect.
    """
    groups = (first, *others)
    means = [x.mean(axis=0) for x in groups]
    low = [x.min(axis=0) for x in groups]
    high = [x.max(axis=0) for x in groups]
    fixed = [lo == hi for lo, hi in zip(low, high)]
    bounds = [np.maximum(np.abs(lo), np.abs(hi)) for lo, hi in zip(low, high)]
    delta = np.stack([means[0] - m for m in means[1:]])
    eps = np.finfo(float).eps
    for i, x in enumerate(others, 1):
        d = delta[i - 1]
        both = fixed[0] & fixed[i]
        d[both] = low[0][both] - low[i][both]
        # Bound absolute error from summing, dividing and subtracting.
        limit = 2 * eps * (len(first) + len(x) + 2) * np.maximum(bounds[0], bounds[i])
        for j in np.flatnonzero(~both & (np.abs(d) <= limit)):
            a = sum(Fraction(float(v)) for v in first[:, j]) / len(first)
            b = sum(Fraction(float(v)) for v in x[:, j]) / len(x)
            d[j] = float(a - b)
    return delta, np.logical_and.reduce(fixed)


@dataclass(frozen=True)
class RankScores:
    """Directional scores have shape (2, p), with +1 first and -1 second.

    Curves and weights have shape (2, r, p) with r one-based tumor ranks.
    h and a are the fractions strictly below each oriented threshold. The
    thresholds here are training values, never the final classifier cutoff.
    """

    m2: np.ndarray
    reversed: np.ndarray
    pooled: np.ndarray
    ranks: np.ndarray
    weights: np.ndarray
    thresholds: np.ndarray
    h: np.ndarray
    a: np.ndarray
    tie_sign: np.ndarray

    def best(self, rule="m2"):
        """Return maximum score and matching direction per column for a rule."""
        scores = {"m2": self.m2, "reversed": self.reversed, "pooled": self.pooled}[rule]
        return best_direction(scores, self.tie_sign)

    def audit(self, j, tumors, healthy, margins):
        """Export JSON-safe training curves and both directional gaps for column j."""
        out = {}
        for d, u in enumerate((1, -1)):
            use = self.weights[d, :, j] > 0
            t = self.thresholds[d, use, j]
            h, a = self.h[d, use, j], self.a[d, use, j]
            ties = {
                s: (u * x[:, j, None] == t).sum(axis=0).tolist()
                for s, x in zip(("T", "H", "A"), (tumors, healthy, margins))
            }
            out[str(u)] = dict(
                ranks=self.ranks[use].tolist(),
                weights=self.weights[d, use, j].tolist(),
                oriented_thresholds=t.tolist(),
                h=h.tolist(),
                a=a.tolist(),
                equal_to_threshold=ties,
                limiting_source=np.where(h < a, "H", np.where(h > a, "A", "equal")).tolist(),
                crossing=bool((h < a).any() and (h > a).any()),
                minimum_inside=float(self.m2[d, j]),
                minimum_outside=float(self.reversed[d, j]),
                directional_gap=float(self.reversed[d, j] - self.m2[d, j]),
            )
        return out


def best_direction(directional, tie_sign):
    """Resolve directional equality by pooled effect sign, with zero mapped to +1."""
    plus, minus = directional
    signs = np.where(plus == minus, tie_sign, np.where(plus > minus, 1, -1))
    return np.maximum(plus, minus), signs


def _counts(control, cuts):
    """Count controls strictly below each cutoff with bounded comparison batches."""
    result = np.empty(cuts.shape, dtype=np.int64)
    step = max(1, 2_000_000 // (len(cuts) * len(control)))
    for start in range(0, cuts.shape[1], step):
        ix = slice(start, start + step)
        result[:, ix] = (control[:, None, ix] < cuts[None, :, ix]).sum(axis=0)
    return result


def _summaries(ch, ca, nh, na, mass):
    # Put both empirical CDFs on a common integer denominator before comparing.
    # Fixture-sized sums fit int64. Use Python integers for larger combinations.
    scale = lcm(nh, na)
    high = 2 * scale * sum(int(w) for w in mass.max(axis=1))
    dtype = object if high > np.iinfo(np.int64).max else np.int64
    mass = np.asarray(mass, dtype=dtype)
    h = ch.astype(dtype, copy=False) * (scale // nh)
    a = ca.astype(dtype, copy=False) * (scale // na)
    den = mass.sum(axis=0) * scale
    hsum, asum = (h * mass).sum(axis=0), (a * mass).sum(axis=0)
    inside = (np.minimum(h, a) * mass).sum(axis=0)
    outside = np.minimum(hsum, asum)
    return [
        np.asarray(value, dtype=float)
        for value in (inside / den, outside / den, (hsum + asum) / (2 * den))
    ]


def score(tumors, healthy, margins, *, calibration_size=20, cutoff_rank=3, weighting="exact"):
    """Compute unscreened training summaries for each column of three 2-D arrays.

    With weighting='exact', cutoff_rank is the one-based order statistic among
    calibration_size hypothetical fitting tumors drawn without replacement.
    A qualifying control must be strictly below the same oriented tumor value.
    Both groups are evaluated at each value, then combined in either order.

    The other options are 'single' (one rank at empirical 90% sensitivity),
    'tail' (uniform over all ranks reaching at least 90%, including ties) and
    'all' (uniform over every rank). They ignore hypothetical subset parameters.
    All inputs must already be imputed, finite and aligned by the caller.
    """
    t, h, a = (np.asarray(x, dtype=float) for x in (tumors, healthy, margins))
    for x in (t, h, a):
        if x.ndim != 2 or not x.size or x.shape[1] != t.shape[1] or not np.isfinite(x).all():
            raise ValueError("Need nonempty finite 2-D fitting groups with equal widths")
    n = len(t)
    target = n // 10 + 1  # n - ceil(0.9*n) + 1, using exact integers.
    if weighting == "exact":
        distribution = rank_weights(n, calibration_size, cutoff_rank)
        ranks = np.array([r for r, _ in distribution])
        total = comb(n, calibration_size)
        mass = np.array([int(w * total) for _, w in distribution], dtype=object)[:, None]
    elif weighting in ("single", "tail", "all"):
        ranks = np.array([target]) if weighting == "single" else np.arange(1, n + 1)
        mass = np.ones((len(ranks), 1), dtype=np.int64)
    else:
        raise ValueError("Unknown rank weighting")
    ordered = np.sort(t, axis=0)
    parts = []
    for sign in (1, -1):
        directed = ordered if sign == 1 else -ordered[::-1]
        cuts = directed[ranks - 1]
        if weighting == "tail":
            mass = (cuts <= directed[target - 1]).astype(np.int64)
        ch = _counts(sign * h, cuts)
        ca = _counts(sign * a, cuts)
        values = _summaries(ch, ca, len(h), len(a), mass)
        weights = np.asarray(mass / mass.sum(axis=0), dtype=float)
        parts.append(
            (*values, np.broadcast_to(weights, cuts.shape), cuts, ch / len(h), ca / len(a))
        )
    m2, reverse, pool, weights, cuts, sh, sa = [np.stack(v) for v in zip(*parts)]
    delta, _ = mean_contrasts(t, np.vstack((h, a)))
    tie = np.where(delta[0] < 0, -1, 1)
    return RankScores(m2, reverse, pool, ranks, weights, cuts, sh, sa, tie)
