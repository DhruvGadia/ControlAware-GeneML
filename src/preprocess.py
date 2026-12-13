"""Training-only filtering, median imputation and standardization.

This module operates on the fitting block supplied by the synthetic design.
Learned parameters are reused on reserved specimens without refitting.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .guards import require

ELIGIBLE, HIGH_MISSING, CONSTANT = 0, 1, 2
SCALE_FLOOR = 1e-8


def ordered_digest(ids):
    """Lowercase SHA-256 of one UTF-8 identifier per line, with a final LF."""
    return hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()


def gene_status(x_fit):
    """Classify genes on fitting specimens alone. High missingness takes priority."""
    values = np.asarray(x_fit, dtype=float)
    require(
        values.ndim == 2 and len(values) >= 2 and values.shape[1] > 0,
        "Need at least two fitting specimens and one gene",
    )
    require(not np.isinf(values).any(), "Infinite expression")
    too_missing = np.isnan(values).sum(axis=0) * 10 > len(values)
    constant = np.fmin.reduce(values) == np.fmax.reduce(values)
    return np.where(too_missing, HIGH_MISSING, np.where(constant, CONSTANT, ELIGIBLE)).astype(
        "uint8"
    )


@dataclass(frozen=True)
class TrainTransform:
    """Parameters learned on one allowed set, indexed in eligible gene order."""

    genes: tuple[str, ...]
    median: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    def apply(self, x, genes, *, standardize=True):
        """Apply stored values without refitting. Input must contain just these genes."""
        require(tuple(genes) == self.genes, "Incorrect or reordered genes")
        x = np.asarray(x, dtype=float)
        require(x.ndim == 2 and x.shape[1] == len(self.genes), "Expression shape mismatch")
        require(not np.isinf(x).any(), "Infinite expression")
        clean = np.where(np.isnan(x), self.median, x)
        return (clean - self.center) / self.scale if standardize else clean


@dataclass(frozen=True)
class TrainingViews:
    gsm: tuple[str, ...]
    raw_imputed: np.ndarray
    standardized: np.ndarray
    transform: TrainTransform


def _prepare(fit, status):
    """Pure numerical helper. The public caller enforces specimen membership."""
    valid = status == ELIGIBLE
    require(valid.any(), "No usable features")
    genes = tuple(fit.columns[valid])
    values = fit.to_numpy(dtype=float)[:, valid]
    medians = np.nanmedian(values, axis=0)
    raw = np.where(np.isnan(values), medians, values)
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0, ddof=1), SCALE_FLOOR)
    transform = TrainTransform(genes, medians, center, scale)
    standardized = transform.apply(raw, genes)
    for array in (medians, center, scale, raw, standardized):
        array.setflags(write=False)
    return TrainingViews(tuple(fit.index), raw, standardized, transform)
