"""Fitting, thresholding, and evaluation operate on disjoint input objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .checkpoints import checksum
from .design import Role, Training, m1_draws, perturb
from .guards import require
from .learner import elastic_entry, fit_ridge
from .metrics import calibrate
from .preprocess import TrainTransform
from .selectors import STABILITY, Infeasible, _effects, ranked, select

CORE = ("pooled", "signed_min", "min_auc", "m1", "m2", "reversed")
WEIGHTED = ("m2", "reversed", "weighted_pool")
B_METHODS = CORE + (
    "weighted_pool",
    "single_cutoff",
    "uniform_tail",
    "uniform_tail_rev",
    "uniform_all",
    "uniform_all_rev",
    "stability_pool",
    "stability_min",
    "intersection",
    "gradient",
    "ridge",
    "elastic",
)
A_METHODS = ("pooled", "single", "chga", "all_ridge")


@dataclass(frozen=True)
class Spec:
    method: str
    k: int = 10
    tie: int = 0
    rank: int = 3
    draws: int = 100
    replicate: int = 0

    @property
    def label(self):
        name = self.method
        if self.replicate:
            name += f"-{self.replicate:03d}"
        if self.k != 10:
            name += f"-size{self.k}"
        if self.tie:
            name += f"-tie{self.tie}"
        if self.rank != 3:
            name += f"-rank{self.rank}"
        if self.draws != 100:
            name += f"-draws{self.draws}"
        return name


def policies(fit, arm, smoke=False):
    """Pure prospective policy list. Smoke reductions apply to fixtures only."""
    is_b = arm.startswith("B")
    specs = [Spec(m) for m in (B_METHODS if is_b else A_METHODS)]
    specs.extend(Spec("random", replicate=i) for i in range(1, 2 if smoke else 101))
    if is_b:
        specs.extend(Spec("pseudo", replicate=i) for i in range(1, 2 if smoke else 21))
        specs.extend(Spec(m, rank=2) for m in WEIGHTED)
        if fit.startswith("r01") and not smoke:
            specs.append(Spec("m1", draws=300))
        if not smoke:
            specs.extend(Spec(m, k=k) for k in (5, 20) for m in CORE)
    if not smoke:
        tie_methods = B_METHODS if is_b else ("pooled", "single")
        specs.extend(Spec(m, tie=i) for i in range(1, 4) for m in tie_methods)
    require(len(set(s.label for s in specs)) == len(specs), "Duplicate policy")
    return tuple(specs)


def _joint(method, z, tissue, genes, k, seed):
    if method == "ridge":
        fit = fit_ridge(z, tissue)
        scores = np.abs(fit["coef"])
        signs = np.sign(fit["coef"])
    else:
        fit = elastic_entry(z, tissue, k=k)
        scores = fit["scores"]
        signs = fit["entry_signs"]
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < k:
        raise Infeasible(f"Only {len(valid)} joint model entrants")
    ix = valid[ranked(scores[valid], tuple(genes[j] for j in valid), k, seed)].tolist()
    diag = dict(fit["diagnostics"])
    boundary = np.round(scores[ix[-1]], 12)
    ties = np.round(scores[valid], 12) == boundary
    diag["boundary_tie_count"] = int(ties.sum())
    diag["boundary_tie_split"] = bool(ties.sum() > (np.round(scores[ix], 12) == boundary).sum())
    return dict(indices=ix, scores=scores[ix].tolist(), signs=signs[ix].tolist(), diagnostics=diag)


class FitCache:
    """Short-lived fitting summaries. One training object, one schedule, no reserved data."""

    def __init__(self, train):
        self.train = train
        self.design = None
        self.values = {}

    def bind(self, design, train):
        require(train is self.train, "Cannot reuse a cache across training inputs")
        if self.design is None:
            self.design = design
            self.values["seeds"] = tuple(str(design.seed("gene_tie", "all", i)) for i in range(4))
        require(self.design is design, "Cannot reuse a cache across schedules")
        return self.values


def choose(design, train: Training, spec: Spec, perturbation=None, *, cache=None):
    """Return a panel using only a validated fitting slice and its declared subdraws."""
    role, views = train.role, train.views
    genes = views.transform.genes
    m = spec.method
    shared = None
    if cache is not None:
        require(perturbation is None, "No shared cache for nested draws")
        shared = cache.bind(design, train)
    if m not in (
        B_METHODS + ("random", "pseudo") if role.arm.startswith("B") else A_METHODS + ("random",)
    ):
        raise ValueError("Method outside scope of arm")
    seed = design.seed("gene_tie", "all", spec.tie)
    labels = np.asarray(role.tissue)
    if m in ("ridge", "elastic"):
        return _joint(m, views.standardized, labels, genes, spec.k, seed)
    if m == "all_ridge" or m == "chga":
        if m == "chga" and "1113" not in genes:
            raise Infeasible("Fixed CHGA is unavailable. No substitution.")
        ix = [genes.index("1113")] if m == "chga" else list(range(len(genes)))
        return dict(
            indices=ix,
            scores=[None] * len(ix),
            signs=[None] * len(ix),
            diagnostics={"rule": "fixed ID" if m == "chga" else "all eligible"},
        )
    kwargs = {}
    if m != "pseudo" and spec.draws == 100:
        kwargs["_shared"] = shared
    if m in STABILITY:
        scheduled = m1_draws(design, train, spec.draws, perturbation)
        if perturbation is not None and perturbation[0] == 20:
            first = next(scheduled)
            # Exhaust and validate all keys. The 20-of-20 draws reference one
            # canonical array. A changed draw must never be counted by proxy.
            rest = list(scheduled)
            require(
                len(rest) == spec.draws - 1 and all(item is first for item in rest),
                "Stress draws are not identical",
            )
            kwargs.update(draws=(first,), _multiplicity=spec.draws)
        else:
            kwargs["draws"] = scheduled
    if m == "random":
        kwargs["random_seed"] = design.seed("random_genes", role.fit, spec.replicate)
    if m == "pseudo":
        groups = design.subset(role, "pseudo", spec.replicate)
        artificial = {g: c for c, group in zip("THA", groups) for g in group}
        labels = np.array([artificial[g] for g in role.ids])
        m = "m2"
    return select(
        "pooled" if m == "single" else m,
        views.raw_imputed,
        labels,
        genes,
        k=1 if m == "single" else spec.k,
        seed=seed,
        cutoff_rank=spec.rank,
        **kwargs,
    )


def train_model(design, train: Training, spec: Spec, cache=None):
    """Fit the common learner. C and test arrays are deliberately absent from the signature."""
    role = train.role
    require(
        role == design.role(role.fit, role.arm, "train"), "Only a full fitting role may be refitted"
    )
    view = train.views
    require(
        tuple(train.raw.index) == view.gsm == role.ids
        and tuple(train.raw.columns) == view.transform.genes,
        "Training misalignment",
    )
    result = choose(design, train, spec, cache=cache)
    ix = result.pop("indices")
    target = {"chga": 1, "single": 1, "all_ridge": train.raw.shape[1]}.get(spec.method, spec.k)
    require(len(set(ix)) == len(ix) == target, "Incomplete or duplicate panel")
    x = view.standardized[:, ix]
    fit = fit_ridge(
        x, role.tissue
    )  # always use the original fixture groups, even for pseudo ranking
    tf = view.transform
    genes = [tf.genes[j] for j in ix]
    training_means = {t: x[np.array(role.tissue) == t].mean(axis=0) for t in set(role.tissue)}
    shift = None
    if "H" in training_means and "A" in training_means:
        shift = (fit["coef"] * (training_means["H"] - training_means["A"])).tolist()
    return dict(
        fit_id=role.fit,
        arm=role.arm,
        policy=spec.label,
        settings=asdict(spec),
        training=train.fingerprint,
        selection=result,
        genes=genes,
        medians=tf.median[ix].tolist(),
        center=tf.center[ix].tolist(),
        scale=tf.scale[ix].tolist(),
        intercept=fit["intercept"],
        coef=fit["coef"].tolist(),
        solver=fit["diagnostics"],
        source_logit_shift=shift,
        train_scores=(fit["intercept"] + x @ fit["coef"]).tolist(),
        train_ids=list(role.ids),
    )


def panel_effects(train, genes):
    """Audit signed T-minus-control contrasts in panel order, always using true sources."""
    idx = train.raw.columns.get_indexer(genes)
    require((idx >= 0).all() and len(set(genes)) == len(genes), "Invalid panel for effect audit")
    labels = np.asarray(train.role.tissue)
    order = [g for g in "THA" if g in labels]
    x = train.views.raw_imputed[:, idx]
    values, _ = _effects(*(x[labels == g] for g in order))
    return {g: v.tolist() for g, v in zip(order[1:], values, strict=True)}


def _reserved(design, model, role, frame, phase):
    require(
        role == design.role(model["fit_id"], model["arm"], phase) and role.role == phase,
        "Wrong scoring role",
    )
    require(tuple(frame.index) == role.ids and frame.columns.is_unique, "Misordered scoring rows")
    genes = tuple(model["genes"])
    tf = TrainTransform(genes, *(np.array(model[k]) for k in ("medians", "center", "scale")))
    z = tf.apply(frame.loc[:, list(genes)].to_numpy(), genes)
    terms = z * np.array(model["coef"])
    score = model["intercept"] + z @ model["coef"]
    require(
        np.allclose(terms.sum(axis=1) + model["intercept"], score, rtol=1e-10, atol=1e-9),
        "Logit reconstruction failed",
    )
    return score, terms


def calibrate_model(design, model, role: Role, frame):
    scores, _ = _reserved(design, model, role, frame, "calibration")
    require(set(role.tissue) == {"T"}, "Calibration includes controls")
    ranks = (2,) if model["settings"]["rank"] == 2 else (3, 2)
    return dict(
        scores=scores.tolist(),
        calibration_ids=list(role.ids),
        model_sha256=checksum(model),
        thresholds={str(k): calibrate(scores, k=k) for k in ranks},
    )


def evaluate_model(design, model, cut, role: Role, frame):
    """Lock predictions and contributions. Outcome metrics wait for the full prediction seal."""
    require(cut["model_sha256"] == checksum(model), "Calibration belongs to a different model")
    expected = {"2"} if model["settings"]["rank"] == 2 else {"2", "3"}
    require(set(cut["thresholds"]) == expected, "Incorrect threshold collection")
    require(
        tuple(cut["calibration_ids"]) == design.role(role.fit, role.arm, "calibration").ids,
        "Wrong calibration sample order",
    )
    for k, threshold in cut["thresholds"].items():
        require(threshold == calibrate(cut["scores"], k=int(k)), "Changed threshold")
    scores, terms = _reserved(design, model, role, frame, "test")
    calls = {
        k: (scores >= threshold).astype(int).tolist() for k, threshold in cut["thresholds"].items()
    }
    return dict(
        fit_id=role.fit,
        arm=role.arm,
        policy=model["policy"],
        test_ids=list(role.ids),
        donors=list(role.donors),
        tissue=list(role.tissue),
        calls=calls,
        scores=scores.tolist(),
        thresholds=cut["thresholds"],
        contributions=terms.tolist() if len(model["genes"]) <= 20 else None,
    )


def stability_pair(design, train, size, index, methods=CORE):
    """Selection-only paired perturbations, with no calibration threshold or coefficient fit."""
    require(train.role.arm == "B", "Stability is a full B diagnostic")
    out = {}
    for member in (1, 2):
        key = size, index, member
        sub = perturb(design, train, *key)
        for m in methods:
            result = choose(design, sub, Spec(m), key)
            out.setdefault(m, []).append([sub.views.transform.genes[i] for i in result["indices"]])
    return {
        m: dict(panels=panels, jaccard=len(set(a) & set(b)) / len(set(a) | set(b)))
        for m, panels in out.items()
        for a, b in [panels]
    }
