"""Postprocessing of fixed training records and aligned held-out contribution terms.

These descriptive functions do not load data, choose a model, or alter decisions.
The explanatory unit is a logit contribution relative to each fit's training mean.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import comb

import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _tie(gene):
    return sha256(f"20261212/{gene}".encode("utf-8")).digest(), gene


def _panel(model):
    genes = model["genes"]
    _check(
        0 < len(genes) == len(set(genes)) and all(isinstance(g, str) and g for g in genes),
        "Panel must contain distinct nonempty gene IDs",
    )
    coef = np.asarray(model["coef"], dtype=float)
    _check(coef.shape == (len(genes),) and np.isfinite(coef).all(), "Invalid coefficients")
    directions = model["selection"]["signs"]
    _check(
        len(directions) == len(genes) and all(v in (None, 0, -1, 1) for v in directions),
        "Invalid selection directions",
    )
    return {g: (int(np.sign(b)), int(s or 0)) for g, b, s in zip(genes, coef, directions)}


def _models(models):
    _check(bool(models), "Need at least one completed model")
    _check(
        len({(m["arm"], m["policy"], len(m["genes"])) for m in models}) == 1,
        "Expected one arm, policy and panel size",
    )
    index = {m["fit_id"]: _panel(m) for m in models}
    _check(len(index) == len(models), "Duplicate fit")
    return index


def _boundary(models):
    diagnostics = [m["selection"]["diagnostics"] for m in models]
    sizes = [d["boundary_tie_count"] for d in diagnostics if "boundary_tie_count" in d]
    splits = [d["boundary_tie_split"] for d in diagnostics if "boundary_tie_split" in d]
    return {
        "reported": len(sizes),
        "tied": int(sum(n > 1 for n in sizes)),
        "max_tied_at_cutoff": int(max(sizes)) if sizes else None,
        "split_reported": len(splits),
        "split_ties": int(sum(splits)),
    }


def _agreement(same, total, joint):
    # A zero/undefined sign is explicitly counted, never an agreement.
    return {
        "agreed": int(same),
        "defined_pairs": int(total),
        "joint_pairs": int(joint),
        "undefined_pairs": int(joint - total),
        "fraction": same / total if total else None,
    }


def _sign_summary(signs):
    counts = Counter(signs)
    up, down = counts[1], counts[-1]
    n = len(signs)
    majority = 1 if up * 2 > n else -1 if down * 2 > n else None
    return {
        "positive": up,
        "negative": down,
        "zero_or_undefined": counts[0],
        "majority": majority,
        "indeterminate": majority is None,
        "agreement": _agreement(comb(up, 2) + comb(down, 2), comb(up + down, 2), comb(n, 2)),
    }


def _jaccard(a, b):
    return len(a & b) / len(a | b)


def compare_panels(left_models, right_models):
    """Compare two policies, aligning complete fits by ID rather than sequence."""
    left_models, right_models = list(left_models), list(right_models)
    left, right = _models(left_models), _models(right_models)
    _check(left.keys() == right.keys(), "Unmatched fit schedules")
    overlaps, signs = [], []
    for fit in sorted(left):
        a, b = left[fit], right[fit]
        overlaps.append(_jaccard(set(a), set(b)))
        signs.extend((a[g], b[g]) for g in a.keys() & b.keys())
    out = {
        "fits": len(left),
        "mean_jaccard": float(np.mean(overlaps)),
        "identical_panels": sum(x == 1 for x in overlaps),
        "boundary_left": _boundary(left_models),
        "boundary_right": _boundary(right_models),
    }
    for i, kind in enumerate(("coefficient_sign", "selection_direction")):
        valid = [(a[i], b[i]) for a, b in signs if a[i] and b[i]]
        out[kind] = _agreement(sum(x == y for x, y in valid), len(valid), len(signs))
    return out


def _occurrences(models, evaluations):
    grouped = defaultdict(list)
    for model, evaluation in zip(models, evaluations, strict=True):
        for key in ("fit_id", "arm", "policy"):
            _check(
                isinstance(model[key], str)
                and model[key].strip()
                and evaluation.get(key) == model[key],
                "Missing or mismatched evaluation " + key,
            )
        genes = model["genes"]
        keys = list(zip(evaluation["donors"], evaluation["tissue"], strict=True))
        _check(len(set(keys)) == len(keys) > 0, "Duplicate or empty donor/tissue rows")
        terms = np.asarray(evaluation["contributions"], dtype=float)
        scores = np.asarray(evaluation["scores"], dtype=float)
        _check(
            terms.shape == (len(keys), len(genes))
            and scores.shape == (len(keys),)
            and np.isfinite(terms).all()
            and np.isfinite(scores).all(),
            "Expected aligned finite panel contributions and scores",
        )
        _check(
            np.allclose(model["intercept"] + terms.sum(axis=1), scores, atol=1e-9, rtol=1e-10),
            "Contributions do not reconstruct the fitted logits",
        )
        for key, row in zip(keys, terms):
            grouped[key].append(dict(zip(genes, row)))
    return grouped


def _variation(grouped, size):
    """Genes absent in a particular appearance contribute exactly zero.

    Report the root sum of sample variances over the union of a donor's
    observed genes. Genes absent throughout have zero variance. For each
    depth, first average pairwise top-list Jaccard within a donor/tissue,
    then take an equal-donor mean within each tissue.
    """
    people, overlaps = [], defaultdict(list)
    for (donor, tissue), observations in sorted(grouped.items()):
        row = {
            "donor": donor,
            "tissue": tissue,
            "appearances": len(observations),
            "logit_terms_sd_norm": None,
            "max_gene_sd": None,
        }
        if len(observations) > 1:
            genes = sorted(set().union(*observations))
            zero_filled = [[o.get(g, 0.0) for g in genes] for o in observations]
            sd = np.std(zero_filled, axis=0, ddof=1)
            row.update(logit_terms_sd_norm=float(np.linalg.norm(sd)), max_gene_sd=float(sd.max()))
            ranks = [sorted(o, key=lambda g: (-abs(o[g]), _tie(g))) for o in observations]
            js = np.zeros(size)
            for a, b in combinations(ranks, 2):
                aa, bb = set(), set()
                for depth, (x, y) in enumerate(zip(a, b)):
                    aa.add(x)
                    bb.add(y)
                    js[depth] += _jaccard(aa, bb)
            overlaps[tissue].append(js / comb(len(ranks), 2))
        people.append(row)
    return {
        "donor_tissue": people,
        "depths": list(range(1, size + 1)),
        "top_absolute_jaccard": {
            t: {"repeated_donors": len(values), "means": np.mean(values, axis=0).tolist()}
            for t, values in sorted(overlaps.items())
        },
    }


def explain(models, evaluations):
    """Summarize aligned output from train_model and evaluate_model for one policy.

    The frequency-based list is descriptive. Only the prespecified full-B
    50-fit ten-gene analysis can supply the later consensus signature.
    The list depends solely on the training records, never evaluation terms.
    """
    models, evaluations = list(models), list(evaluations)
    panels = _models(models)
    size = len(models[0]["genes"])
    _check(size <= 20, "All-gene fits do not store per-gene contributions")
    signs = defaultdict(list)
    for panel in panels.values():
        for gene, pair in panel.items():
            signs[gene].append(pair)
    by_gene = {}
    for gene in sorted(signs, key=lambda g: (-len(signs[g]), _tie(g))):
        pairs = signs[gene]
        defined = [(x, y) for x, y in pairs if x and y]
        by_gene[gene] = {
            "selections": len(pairs),
            "frequency": len(pairs) / len(models),
            "coefficient_sign": _sign_summary([x for x, _ in pairs]),
            "selection_direction": _sign_summary([y for _, y in pairs]),
            "reversals": sum(x != y for x, y in defined),
            "defined_directions": len(defined),
        }
    consensus = [
        {"gene": g, "sign": by_gene[g]["coefficient_sign"]["majority"]}
        for g in list(by_gene)[:size]
    ]
    return {
        "fits": len(models),
        "size": size,
        "genes": by_gene,
        "consensus": consensus,
        "boundary": _boundary(models),
        "contributions": _variation(_occurrences(models, evaluations), size),
    }
