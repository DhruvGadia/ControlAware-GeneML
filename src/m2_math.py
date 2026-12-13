"""Exact arithmetic for synthetic tests of the M2 identities.

Reference implementations for small enumeration and identity checks.
The subset distribution is conditional on the supplied synthetic fitting scores.
"""

from bisect import bisect_left
from fractions import Fraction
from math import comb, isfinite


def rank_weights(n, m, k):
    """Return (one-based rank, probability) pairs only on the positive support."""
    if not all(type(v) is int for v in (n, m, k)) or not 1 <= k <= m <= n:
        raise ValueError("Expected positive integers with k <= m <= n")
    return tuple(
        (i, Fraction(comb(i - 1, k - 1) * comb(n - i, m - k), comb(n, m)))
        for i in range(k, n - m + k + 1)
    )


def _ordered(values):
    seq = tuple(values)
    if not seq or not all(isfinite(x) for x in seq):
        raise ValueError("A nonempty set of finite test scores is required")
    return sorted(seq)


def strict_specificity(controls, cutoff):
    """A score equal to an inclusive positive threshold is not a true negative."""
    if not isfinite(cutoff):
        raise ValueError("Expected a finite test cutoff")
    c = _ordered(controls)
    return Fraction(bisect_left(c, cutoff), len(c))


def directional_pair(tumors, healthy, margins, m, k):
    """Compare weighted minimum and minimum of weighted means in a fixed direction."""
    t, h, a = map(_ordered, (tumors, healthy, margins))
    w_min = h_mean = a_mean = Fraction(0)
    for i, probability in rank_weights(len(t), m, k):
        cutoff = t[i - 1]
        h_spec = Fraction(bisect_left(h, cutoff), len(h))
        a_spec = Fraction(bisect_left(a, cutoff), len(a))
        w_min += probability * min(h_spec, a_spec)
        h_mean += probability * h_spec
        a_mean += probability * a_spec
    return w_min, min(h_mean, a_mean)
