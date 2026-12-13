"""Weighted logistic training kernels for already standardized fitting rows.

The caller provides only permitted *training* observations. These functions
never read a dataset, center features, choose a cutoff, or evaluate specimens.
Penalty units are those of the weighted mean loss, with unpenalized intercept.
"""

from __future__ import annotations

import numpy as np

RIDGE_PENALTY = 0.1
MIX = 0.5
PATH_LENGTH = 100
MIN_RATIO = 0.001
_TOL = 1e-9
_NEWTON_STEPS = 100
_PROX_STEPS = 20_000


def _inputs(Z, tissue):
    if np.iscomplexobj(Z):
        raise ValueError("Real-valued standardized features are required")
    x = np.asarray(Z, dtype=np.float64)
    t = np.asarray(tissue)
    if x.ndim != 2 or not x.size or t.shape != (len(x),):
        raise ValueError("Expected a nonempty matrix with one tissue label per row")
    if not np.isfinite(x).all():
        raise ValueError("Fitting features must be finite")
    groups = set(t.tolist())
    if "T" not in groups or len(groups) < 2 or not groups <= {"T", "H", "A"}:
        raise ValueError("Use T and at least one of H and A")
    totals = {c: 0.5 if c == "T" else 0.5 / (len(groups) - 1) for c in sorted(groups)}
    weights = np.empty(len(t))
    for c, total in totals.items():
        rows = t == c
        weights[rows] = total / rows.sum()
    return x, np.where(t == "T", 1.0, -1.0), weights, totals


def _logistic(logits, signs, weights):
    """Weighted loss, first and second derivatives w.r.t. each logit."""
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite training logits")
    margin = signs * logits
    loss = weights @ np.logaddexp(0.0, -margin)
    residual = -weights * signs * np.exp(-np.logaddexp(0.0, margin))
    a = np.exp(-np.abs(margin))
    curvature = weights * a / (1.0 + a) ** 2
    return float(loss), residual, curvature


def _newton(x, curvature, gb, gc):
    """Eliminate the intercept analytically, then solve on the smaller axis."""
    total = curvature.sum()
    if total <= 0:
        raise RuntimeError("No numerical intercept curvature")
    mean = (curvature @ x) / total
    a = np.sqrt(curvature)[:, None] * (x - mean)
    rhs = mean * gc - gb
    n, p = x.shape
    # Solve (a.T @ a + lambda I) d = rhs. The sample-space identity
    # avoids allocating a p-by-p matrix on all-gene fits.
    if p <= n:
        d = np.linalg.solve(a.T @ a + RIDGE_PENALTY * np.eye(p), rhs)
    else:
        v = np.linalg.solve(a @ a.T + RIDGE_PENALTY * np.eye(n), a @ rhs)
        d = (rhs - a.T @ v) / RIDGE_PENALTY
    return d, float(-gc / total - mean @ d)


def fit_ridge(Z, tissue):
    """Fit fixed-penalty logistic regression using NumPy and a Newton search.

    Z is n-by-p with one tissue string per row. T gets total weight 1/2.
    Controls share the other half equally across the sources present.
    Returns intercept, coefficient vector in input order and fit diagnostics.
    Failed fits raise an exception instead of returning partial coefficients.
    """
    x, signs, w, totals = _inputs(Z, tissue)
    beta, offset = np.zeros(x.shape[1]), 0.0
    trace = []
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for iteration in range(_NEWTON_STEPS + 1):
            loss, residual, curvature = _logistic(x @ beta + offset, signs, w)
            penalty = 0.5 * RIDGE_PENALTY * float(beta @ beta)
            obj = loss + penalty
            gb = x.T @ residual + RIDGE_PENALTY * beta
            gc = float(residual.sum())
            norm = max(abs(gc), float(np.abs(gb).max()))
            trace.append(norm)
            if norm < _TOL:
                return {
                    "intercept": offset,
                    "coef": beta,
                    "diagnostics": {
                        "converged": True,
                        "iterations": iteration,
                        "max_abs_gradient": norm,
                        "gradient_trace": trace,
                        "lambda": RIDGE_PENALTY,
                        "group_weights": totals,
                        "weighted_loss": loss,
                        "penalty": penalty,
                        "objective": obj,
                        "solver": "newton" if x.shape[1] <= len(x) else "woodbury-newton",
                    },
                }
            d, dc = _newton(x, curvature, gb, gc)
            slope = float(gb @ d + gc * dc)
            if slope >= 0.0 or not np.isfinite(slope):
                raise RuntimeError("Ridge step is not a descent direction")
            # Armijo backtracking with roundoff slack near the optimum.
            rate = 1.0
            for _ in range(40):
                b = beta + rate * d
                c = offset + rate * dc
                trial = _logistic(x @ b + c, signs, w)[0]
                trial += 0.5 * RIDGE_PENALTY * float(b @ b)
                if trial <= obj + 1e-4 * rate * slope + 8 * np.finfo(float).eps:
                    beta, offset = b, c
                    break
                rate *= 0.5
            else:
                raise RuntimeError("Ridge backtracking failed")
    raise RuntimeError("Ridge iteration limit reached without convergence")


def _kkt(grad, beta, l1):
    """Coordinate-wise absolute optimality residual for a nonsmooth L1 term."""
    return np.where(
        beta != 0.0, np.abs(grad + l1 * np.sign(beta)), np.maximum(0.0, np.abs(grad) - l1)
    )


def _restricted_fit(x, signs, w, beta, offset, l1, l2, tolerance):
    """Accelerated proximal-gradient solve on a candidate set of columns."""
    design = np.column_stack((np.ones(len(x)), x))
    weighted = np.sqrt(w)[:, None] * design
    gram = weighted @ weighted.T if weighted.shape[1] > len(x) else weighted.T @ weighted
    # Logistic curvature is at most 1/4. This bounds the smooth gradient
    # Lipschitz constant and gives a safe fixed proximal step size.
    bound = 0.25 * np.linalg.eigvalsh(gram)[-1] + l2
    old = np.r_[offset, beta]
    extrapolated = old.copy()
    momentum = 1.0
    for it in range(1, _PROX_STEPS + 1):
        residual = _logistic(design @ extrapolated, signs, w)[1]
        grad = design.T @ residual
        grad[1:] += l2 * extrapolated[1:]
        point = extrapolated - grad / bound
        # Soft-threshold the coefficients only. The intercept remains free.
        point[1:] = np.sign(point[1:]) * np.maximum(0.0, np.abs(point[1:]) - l1 / bound)
        if it % 5 == 0 or np.max(np.abs(point - extrapolated)) * bound < tolerance:
            residual = _logistic(design @ point, signs, w)[1]
            g = design.T @ residual
            err = _kkt(g[1:] + l2 * point[1:], point[1:], l1)
            if max(abs(g[0]), err.max()) < tolerance:
                return point[1:], float(point[0]), it
        if (extrapolated - point) @ (point - old) > 0.0:
            momentum = 1.0
        nxt = (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
        extrapolated = point + (momentum - 1.0) / nxt * (point - old)
        momentum, old = nxt, point
    raise RuntimeError("Elastic-net restricted iteration limit reached")


def _elastic_step(x, signs, w, beta, offset, penalty):
    """Expand the working set until the full KKT conditions are satisfied."""
    l1, l2 = penalty * MIX, penalty * (1.0 - MIX)
    tolerance = min(_TOL, max(1e-13, l1 * 1e-6))
    active = beta != 0.0
    iterations = 0
    for _ in range(x.shape[1] + 1):
        loss, residual, _ = _logistic(x @ beta + offset, signs, w)
        grad = x.T @ residual + l2 * beta
        errors = _kkt(grad, beta, l1)
        norm = float(max(abs(residual.sum()), errors.max()))
        if norm < tolerance:
            return offset, {
                "lambda": float(penalty),
                "max_kkt": norm,
                "iterations": iterations,
                "weighted_loss": loss,
                "objective": float(loss + l1 * np.abs(beta).sum() + 0.5 * l2 * (beta @ beta)),
                "nonzero": int(np.count_nonzero(beta)),
            }
        new = (errors >= tolerance) & ~active
        if iterations and not new.any():
            raise RuntimeError("Elastic-net full and restricted optimality checks disagree")
        active |= new
        if not active.any():
            raise RuntimeError("Elastic-net intercept did not converge")
        coef, offset, steps = _restricted_fit(
            x[:, active], signs, w, beta[active], offset, l1, l2, tolerance / 2.0
        )
        beta[active] = coef
        iterations += steps
    raise RuntimeError("Elastic-net working set failed to converge")


def elastic_entry(Z, tissue, k=10):
    """Rank first appearances on the fixed 100-step elastic-net path.

    Higher scores indicate earlier entry. Simultaneous entrants receive equal
    scores for the caller's ID tie-break. Never-entered features receive -inf
    and must be excluded before selection. Stop only after the entire kth
    entry step, including all ties, or after exhausting the grid.

    Return scores, entry_signs and JSON-safe diagnostics. If feasible is false
    the requested panel cannot be formed on this path. Do not fill its gaps.
    """
    x, signs, w, totals = _inputs(Z, tissue)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    beta, offset = np.zeros(x.shape[1]), 0.0
    scores, entry_signs = np.full(beta.shape, -np.inf), np.zeros(len(beta), dtype=int)
    path = []
    # Class balance makes zero the intercept-only optimum. Lambda_max
    # follows from the all-zero coefficient subgradient condition.
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        highest = float(np.abs(x.T @ (-0.5 * signs * w)).max() / MIX)
        if highest > 0.0:
            grid = np.geomspace(highest, highest * MIN_RATIO, PATH_LENGTH)
            for step, lam in enumerate(grid):
                offset, report = _elastic_step(x, signs, w, beta, offset, lam)
                enters = (beta != 0.0) & ~np.isfinite(scores)
                scores[enters] = PATH_LENGTH - step
                entry_signs[enters] = np.sign(beta[enters]).astype(int)
                count = int(np.isfinite(scores).sum())
                path.append(dict(report, step=step, cumulative_entrants=count))
                if count >= k:
                    break
    count = int(np.isfinite(scores).sum())
    return {
        "scores": scores,
        "entry_signs": entry_signs,
        "diagnostics": {
            "feasible": bool(count >= k),
            "n_entered": count,
            "alpha": MIX,
            "lambda_max": highest,
            "lambda_min_ratio": MIN_RATIO,
            "grid_size": PATH_LENGTH,
            "group_weights": totals,
            "path": path,
            "status": "enough_entrants"
            if count >= k
            else ("zero_lambda_max" if highest == 0.0 else "insufficient_entrants"),
        },
    }
