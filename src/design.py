"""Role-checked in-memory partitions for numerical fixtures."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from . import preprocess as prep
from . import schedules as frozen
from .guards import require


def sha(b):
    return hashlib.sha256(b).hexdigest()


def _rows(b):
    return csv.DictReader(io.StringIO(b.decode("utf-8-sig")))


@dataclass(frozen=True)
class Role:
    fit: str
    arm: str
    role: str
    ids: tuple[str, ...]
    donors: tuple[str, ...]
    tissue: tuple[str, ...]


class Design:
    """A canonical split, its subsets and keys. No expression table is held here."""

    def __init__(self, payload):
        # A caller cannot replace a fixture by supplying a different self-signed lock.
        canonical = frozen.generate()
        require(
            payload.keys() == canonical.keys()
            and payload[frozen.LOCK_FILE] == canonical[frozen.LOCK_FILE],
            "Expected the generated synthetic schedule",
        )
        lock = payload[frozen.LOCK_FILE]
        self.fingerprint = sha(lock)
        manifest = {n: h for h, n in (line.split() for line in lock.decode().splitlines())}
        require(
            len(manifest) == 5 and all(sha(payload[n]) == h for n, h in manifest.items()),
            "Invalid frozen schedule checksum",
        )
        self._roles, self._subsets, self._keys = {}, {}, {}
        grouped = {}
        for r in _rows(payload["splits.csv"]):
            grouped.setdefault((r["fit_id"], r["arm"]), []).append(r)
        self.fits = tuple(sorted({fit for fit, _ in grouped}))
        require(len(self.fits) == 50 and len(grouped) == 300, "Missing configurations")
        for (fit, arm), rows in grouped.items():
            frozen._check_block(rows)
            for role in ("train", "calibration", "test"):
                selected = [r for r in rows if r["role"] == role]
                self._roles[fit, arm, role] = Role(
                    fit,
                    arm,
                    role,
                    *(tuple(r[field] for r in selected) for field in ("gsm", "donor_id", "tissue")),
                )
        for fit in self.fits:
            for role in ("calibration", "test"):
                blocks = [self.role(fit, arm, role) for arm in frozen.ARMS]
                require(
                    len({(b.ids, b.donors, b.tissue) for b in blocks}) == 1, "Unequal reserved rows"
                )
        for row in _rows(payload["subsets.csv"]):
            key = row["fit_id"], row["arm"], row["component"], int(row["index"]), int(row["member"])
            require(key not in self._subsets, "Duplicate subset")
            self._subsets[key] = tuple(tuple(row[t + "_gsms"].split("|")) for t in "THA")
        for row in _rows(payload["seeds.csv"]):
            key = row["component"], row["scope"], int(row["index"])
            require(key not in self._keys, "Duplicate seed key")
            self._keys[key] = row["seed"]
        require(len(self._subsets) == 28000 and len(self._keys) == 7204, "Incomplete schedule")

    def role(self, fit, arm, role):
        return self._roles[fit, arm, role]

    def seed(self, component, scope, index):
        return self._keys[component, scope, index]

    def subset(self, parent, component, index, member=1, *, supplied=None):
        """Require the exact scheduled ordered T,H,A tuple, not merely valid training IDs."""
        require(
            parent.role == "train" and parent == self.role(parent.fit, parent.arm, "train"),
            "Parent must be the canonical full training set",
        )
        key = parent.fit, parent.arm, component, index, member
        require(key in self._subsets, "Unscheduled subset")
        expected = self._subsets[key]
        if supplied is not None:
            require(tuple(tuple(a) for a in supplied) == expected, "Wrong scheduled subset")
        ids = sum(expected, ())
        require(
            len(ids) == len(set(ids)) and set(ids) <= set(parent.ids), "Outside parent fitting role"
        )
        labels = dict(zip(parent.ids, parent.tissue))
        for label, group in zip("THA", expected):
            allowed = "HA" if component == "pseudo" and label != "T" else label
            require(all(labels[g] in allowed for g in group), "Wrong subset tissue")
        if component == "pseudo":
            require(set(ids) == set(parent.ids), "Pseudo grouping lost donors")
        return expected


@dataclass(frozen=True)
class Training:
    role: Role
    raw: pd.DataFrame  # training rows only, before imputation, parent-eligible genes
    views: prep.TrainingViews
    universe: int

    @cached_property
    def fingerprint(self):
        return {
            "train_ids": prep.ordered_digest(self.role.ids),
            "genes": prep.ordered_digest(self.views.transform.genes),
            "n_train": len(self.role.ids),
            "n_eligible": self.raw.shape[1],
            "annotation_universe": self.universe,
        }


def training(design, role, frame, frozen_status=None):
    """Cross the fitting boundary with an exact training slice and no reserved rows."""
    require(
        role.role == "train" and role == design.role(role.fit, role.arm, "train"),
        "Wrong fitting role",
    )
    require(
        tuple(frame.index) == role.ids and frame.columns.is_unique and frame.index.is_unique,
        "Wrong fitting specimen order or duplicate genes",
    )
    status = prep.gene_status(frame)
    if frozen_status is not None:
        require(np.array_equal(status, frozen_status), "Training eligibility differs from freeze")
    views = prep._prepare(frame, status)
    return Training(role, frame.loc[:, list(views.transform.genes)].copy(), views, len(status))


def _slice(parent, ids):
    allowed = set(ids)
    require(len(allowed) == len(ids) and allowed <= set(parent.role.ids), "Out-of-role draw")
    frame = parent.raw.loc[[g for g in parent.role.ids if g in allowed]]
    status = prep.gene_status(frame)
    ix = np.flatnonzero(status == prep.ELIGIBLE)
    tissue = dict(zip(parent.role.ids, parent.role.tissue))
    labels = np.array([tissue[g] for g in frame.index])
    if not len(ix):
        return frame, np.empty((len(frame), 0)), labels, ix
    # Subdraw selectors consume only unstandardized, imputed values. Do not fit
    # an unused scaler, or recompute medians when the subdraw has no missing cells.
    x = frame.to_numpy(dtype=float)[:, ix]
    miss = np.isnan(x)
    if miss.any():
        x = np.where(miss, np.nanmedian(x, axis=0), x)
    return frame, x, labels, ix


def zero_scale_check(parent):
    """Return the preplanned sensitivity input only if every group is constant for a gene."""
    x = parent.views.raw_imputed
    y = np.asarray(parent.role.tissue)
    zero = np.logical_and.reduce([np.ptp(x[y == c], axis=0) == 0 for c in sorted(set(y))])
    flagged = zero & (np.ptp(x, axis=0) > 0)
    if not flagged.any():
        return None, []
    ids = parent.raw.columns[flagged].tolist()
    filtered = parent.raw.loc[:, ~flagged]
    if filtered.empty:
        return None, ids
    view = prep._prepare(filtered, prep.gene_status(filtered))
    return Training(parent.role, filtered, view, parent.universe), ids


def perturb(design, parent, size, index, member):
    """Scheduled stability perturbation for selection only."""
    require(size in (20, 24), "Unknown perturbation size")
    groups = design.subset(parent.role, f"stability{size}", index, member)
    frame, _, labels, _ = _slice(parent, sum(groups, ()))
    status = prep.gene_status(frame)
    view = prep._prepare(frame, status)
    donors = dict(zip(parent.role.ids, parent.role.donors))
    role = Role(
        parent.role.fit,
        parent.role.arm,
        "train",
        tuple(frame.index),
        tuple(donors[g] for g in frame.index),
        tuple(labels),
    )
    return Training(role, frame.loc[:, list(view.transform.genes)], view, parent.universe)


def m1_draws(design, parent, count, perturbation=None):
    role = parent.role
    require(count == 100 or (count == 300 and role.fit.startswith("r01")), "Unscheduled M1 count")
    full = design.role(role.fit, role.arm, "train")
    if perturbation is not None:
        n, j, member = perturbation
        ids = sum(design.subset(full, f"stability{n}", j, member), ())
        selected = set(ids)
        pos = [j for j, g in enumerate(full.ids) if g in selected]
        require(
            role
            == Role(
                full.fit,
                full.arm,
                "train",
                *(tuple(col[j] for j in pos) for col in (full.ids, full.donors, full.tissue)),
            ),
            "Stability parent differs from schedule",
        )
    else:
        require(role == full, "Unexpected M1 parent")
    require(
        tuple(parent.raw.index) == role.ids
        and tuple(parent.raw.columns) == parent.views.transform.genes,
        "Subdraw training frame changed",
    )
    values = parent.raw.to_numpy(dtype=float)
    dense = np.isfinite(values).all()
    if dense:
        values = np.ascontiguousarray(values)
        tissues = np.array(role.tissue)
        positions = {g: j for j, g in enumerate(role.ids)}
        all_genes = np.arange(values.shape[1])
    repeated = None
    for i in range(1, count + 1):
        groups = design.subset(full, "m1", i)
        if perturbation is not None:
            # Restrict the original hash ranking to this perturbed donor pool.
            groups = tuple(
                tuple(
                    frozen._rank(
                        [g for g, t in zip(role.ids, role.tissue) if t == c],
                        f"{role.fit}/{role.arm}/m1/{i}/1/{c}",
                    )[:20]
                )
                for c in "THA"
            )
        ids = sum(groups, ())
        if perturbation is not None and n == 20:
            # All 20 per tissue are drawn every time. Check each key and each
            # restricted set before sharing the identical, canonical row slice.
            require(len(ids) == len(role.ids) == 60 and set(ids) == selected, "Changed stress draw")
            if repeated is not None:
                yield repeated
                continue
        if dense:
            rows = sorted(positions[g] for g in ids)
            raw = values[rows]
            labels = tissues[rows]
            varied = np.ptp(raw, axis=0) > 0
            ix = all_genes if varied.all() else np.flatnonzero(varied)
            if len(ix) != len(all_genes):
                raw = raw[:, ix]
        else:
            _, raw, labels, ix = _slice(parent, ids)
        item = raw, labels, ix
        if perturbation is not None and n == 20:
            repeated = item
        yield item


class ExpressionSource:
    """Keep a single matrix behind a role-checked interface. Never pass it to selectors."""

    def __init__(self, design, frame, mode, fingerprint):
        if mode != "synthetic":
            raise PermissionError("Only artificial fixtures are supported")
        require(
            isinstance(design, Design)
            and design.fingerprint == sha(frozen.generate()[frozen.LOCK_FILE]),
            "Expected the generated synthetic design",
        )
        require(frame.columns.is_unique and frame.index.is_unique, "Repeated identifiers")
        require(tuple(frame.index) == frozen.synthetic_ids(), "Expected ordered SIM fixture rows")
        self.design, self._frame = design, frame
        self.fingerprint = fingerprint

    @property
    def mode(self):
        return "synthetic"

    def _take(self, role, expected):
        require(
            role.role == expected and role == self.design.role(role.fit, role.arm, expected),
            "Unauthorized role",
        )
        return self._frame.loc[list(role.ids)].copy()

    def fit_input(self, fit, arm):
        role = self.design.role(fit, arm, "train")
        return training(self.design, role, self._take(role, "train"))

    def reserved(self, role, phase):
        require(phase in ("test", "calibration"), "Unknown held-out phase")
        return self._take(role, phase)
