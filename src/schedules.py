"""Deterministic grouped splits and nested draws for artificial fixtures.

No sample files are read. Group labels, covariates and SIM identifiers below
are invented for software tests. All manifests remain in memory.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from functools import lru_cache
from types import MappingProxyType

from .guards import require as _require

MASTER = 20261212
ARMS = ("A-H", "A-independent", "A-paired", "B", "B-H14", "B-H15")
COUNTS = {
    "A-H": {"T": 29, "H": 29},
    "A-independent": {"T": 29, "A": 29},
    "A-paired": {"T": 29, "A": 29},
    "B": {"T": 29, "H": 29, "A": 29},
    "B-H14": {"T": 29, "H": 14, "A": 15},
    "B-H15": {"T": 29, "H": 15, "A": 14},
}
FIELDS = "fit_id repeat fold draw arm gsm donor_id tissue role donor_set".split()
LOCK_FILE = "schedule.sha256"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _rank(ids, label):
    # The stable secondary ID key also makes the ordering independent of input order.
    start = f"{MASTER}/{label}/".encode("utf-8")
    return sorted(ids, key=lambda x: (hashlib.sha256(start + x.encode()).digest(), x))


def synthetic_ids():
    """Stable row order shared by fixture generators and the benchmark."""
    return tuple(f"SIM-{i:03d}" for i in range(1, 247))


def synthetic_metadata():
    """Invent paired T/A rows and independent H rows, never observed individuals."""
    ids = iter(synthetic_ids())
    for i in range(148):
        for label in "TA" if i < 98 else "H":
            yield dict(
                gsm=next(ids),
                donor_id=f"fixture-{i:03d}",
                tissue=label,
                sex=("Male", "Female")[i % 2],
                location=("Left", "Right")[i % 2],
                age=40 + i % 27,
            )


def _map_samples():
    by_person = defaultdict(dict)
    covariates = {}
    seen = set()
    for row in synthetic_metadata():
        gsm, person, tissue = row["gsm"], row["donor_id"], row["tissue"]
        _require(gsm.startswith("SIM-") and gsm[4:].isdigit() and person, "Bad specimen key")
        _require(
            tissue in ("T", "H", "A") and tissue not in by_person[person], "Bad tissue pairing"
        )
        _require(gsm not in seen, "Repeated fixture row")
        seen.add(gsm)
        by_person[person][tissue] = gsm
        demo = row["sex"], row["location"], row["age"]
        _require(
            demo[0] in ("Male", "Female") and demo[1] in ("Left", "Right") and 0 < demo[2] <= 120,
            "Unusable matching data",
        )
        _require(covariates.setdefault(person, demo) == demo, "Inconsistent group characteristics")
    _require(seen == set(synthetic_ids()), "Fixture identifier set changed")
    layout = Counter("".join(sorted(group)) for group in by_person.values())
    _require(layout == {"AT": 98, "H": 50}, f"Unexpected donor inventory {layout}")
    return dict(by_person), covariates


def _assignments(by_person):
    patients = {d for d in by_person if "T" in by_person[d]}
    donors = set(by_person) - patients
    for repeat in range(1, 6):
        ro = f"r{repeat:02d}"
        patient_order = _rank(patients, ro + "/patients")
        healthy_order = _rank(donors, ro + "/healthy")
        for fold in range(1, 6):
            outer = f"{ro}_f{fold:02d}"
            test_p = set(patient_order[fold - 1 :: 5])
            test_h = set(healthy_order[fold - 1 :: 5])
            dev_p = _rank(patients - test_p, outer + "/patient-roles")
            dev_h = _rank(donors - test_h, outer + "/healthy-roles")
            c, first, second = dev_p[:20], dev_p[20:49], dev_p[49:78]
            u = dev_h[:29]
            for draw, (p, q) in enumerate(((first, second), (second, first)), 1):
                fit = f"{outer}_d{draw}"
                blocks = {
                    "test_patient": test_p,
                    "test_healthy": test_h,
                    "P": p,
                    "Q": q,
                    "C": c,
                    "U": u,
                    "spare": dev_p[78:] + dev_h[29:],
                }
                labels = {person: b for b, people in blocks.items() for person in people}
                _require(
                    len(labels) == 148 and sum(map(len, blocks.values())) == 148,
                    f"Donor roles do not partition {fit}",
                )
                yield fit, repeat, fold, draw, labels


def _arm_rows(by_person, assignment):
    fit, repeat, fold, draw, labels = assignment
    outer = fit.rsplit("_", 1)[0]
    group = lambda key: {d for d, b in labels.items() if b == key}
    p, q, u = map(group, ("P", "Q", "U"))
    h14 = set(_rank(u, outer + "/small-H")[:14])
    a15 = set(_rank(q, outer + "/small-A")[:15])
    controls = {
        "A-H": (u, set()),
        "A-independent": (set(), q),
        "A-paired": (set(), p),
        "B": (u, q),
        "B-H14": (h14, a15),
        "B-H15": (u - h14, q - a15),
    }
    for arm, (h, a) in controls.items():
        train = {"H": h, "A": a, "T": p}
        items = []
        for d in sorted(by_person):
            for tissue, gsm in by_person[d].items():
                role = "unused"
                if labels[d].startswith("test_"):
                    role = "test"
                elif labels[d] == "C" and tissue == "T":
                    role = "calibration"
                elif d in train[tissue]:
                    role = "train"
                items.append(
                    dict(
                        zip(FIELDS, (fit, repeat, fold, draw, arm, gsm, d, tissue, role, labels[d]))
                    )
                )
        yield sorted(items, key=lambda r: r["gsm"])


def _check_block(rows):
    _require(len(rows) == len({r["gsm"] for r in rows}) == 246, "Incomplete or duplicated block")
    arm = rows[0]["arm"]
    _require(
        arm in ARMS and all(r["arm"] == arm and r["fit_id"] == rows[0]["fit_id"] for r in rows),
        "Mixed arms or configurations",
    )
    counts = defaultdict(Counter)
    assigned = {}
    for r in rows:
        role, person = r["role"], r["donor_id"]
        if role == "unused":
            continue
        _require(role in {"train", "test", "calibration"}, "Unknown role")
        _require(assigned.setdefault(person, role) == role, "Donor crosses role boundaries")
        counts[role][r["tissue"]] += 1
    _require(
        counts["train"] == COUNTS[arm] and counts["calibration"] == {"T": 20},
        "Wrong training or calibration size",
    )
    n = counts["test"]["T"]
    _require(n in (19, 20) and counts["test"] == {"T": n, "A": n, "H": 10}, "Wrong test size")
    _require(
        Counter(assigned.values())
        == {
            "train": 29 if arm == "A-paired" else sum(COUNTS[arm].values()),
            "calibration": 20,
            "test": n + 10,
        },
        "Unexpected donor totals",
    )


def _matched(healthy, margins, covariates):
    """Maximum-cardinality matching within exact sex/side and five-year age caliper.

    Compare youngest available donors in each stratum. If their gap exceeds
    five, the younger cannot match any remaining opposite donor. Otherwise
    matching them is safe by uncrossing any alternatives in age order.
    """

    def pools(ids):
        result = defaultdict(list)
        for d in ids:
            sex, side, age = covariates[d]
            result[sex, side].append((age, d))
        return {k: sorted(v) for k, v in result.items()}

    h, a = pools(healthy), pools(margins)
    for key in sorted(h.keys() & a.keys()):
        i = j = 0
        while i < len(h[key]) and j < len(a[key]):
            ah, dh = h[key][i]
            aa, da = a[key][j]
            if ah < aa - 5:
                i += 1
            elif aa < ah - 5:
                j += 1
            else:
                yield dh, da
                i += 1
                j += 1


def _buffer(fields):
    obj = io.StringIO(newline="")
    writer = csv.writer(obj, lineterminator="\n")
    writer.writerow(fields)
    return obj, writer


def _build_main(by_person, covariates):
    split, sw = _buffer(FIELDS)
    summary, totals = _buffer(
        (
            "fit_id arm n_train_people n_train_T n_train_H n_train_A "
            "n_calibration_T n_test_T n_test_H n_test_A n_unused_arrays "
            "ordered_train_gsms_sha256"
        ).split()
    )
    matching, mw = _buffer(
        "fit_id H_gsm A_gsm H_donor A_donor sex side H_age A_age abs_age_gap".split()
    )
    groups = {}
    for assignment in _assignments(by_person):
        fit, _, _, _, labels = assignment
        for rows in _arm_rows(by_person, assignment):
            _check_block(rows)
            arm = rows[0]["arm"]
            sw.writerows([r[k] for k in FIELDS] for r in rows)
            training = [r for r in rows if r["role"] == "train"]
            grouped = {t: [r["gsm"] for r in training if r["tissue"] == t] for t in "THA"}
            groups[fit, arm] = grouped
            counts = Counter((r["role"], r["tissue"]) for r in rows)
            digest = _digest("".join(r["gsm"] + "\n" for r in training).encode())
            totals.writerow(
                [
                    fit,
                    arm,
                    len({r["donor_id"] for r in training}),
                    *(counts["train", t] for t in "THA"),
                    counts["calibration", "T"],
                    *(counts["test", t] for t in "THA"),
                    sum(r["role"] == "unused" for r in rows),
                    digest,
                ]
            )
        healthy = [d for d, b in labels.items() if b == "U"]
        margins = [d for d, b in labels.items() if b == "Q"]
        for dh, da in _matched(healthy, margins, covariates):
            sex, side, ah = covariates[dh]
            aa = covariates[da][2]
            mw.writerow(
                [
                    fit,
                    by_person[dh]["H"],
                    by_person[da]["A"],
                    dh,
                    da,
                    sex,
                    side,
                    ah,
                    aa,
                    abs(ah - aa),
                ]
            )
    payload = {
        "splits.csv": split.getvalue().encode(),
        "fit_summary.csv": summary.getvalue().encode(),
        "matching.csv": matching.getvalue().encode(),
    }
    return payload, groups


def _subsets(groups):
    out, writer = _buffer("fit_id arm component index member T_gsms H_gsms A_gsms".split())
    for (fit, arm), pool in groups.items():
        if not arm.startswith("B"):
            continue
        prefix = f"{fit}/{arm}"

        def subset(kind, index, member, sizes):
            label = f"{prefix}/{kind}/{index}/{member}"
            columns = ["|".join(_rank(pool[t], f"{label}/{t}")[:k]) for t, k in zip("THA", sizes)]
            writer.writerow([fit, arm, kind, index, member, *columns])

        control_n = 20 if arm == "B" else 10
        for index in range(1, 301 if fit.startswith("r01") else 101):
            subset("m1", index, 1, (20, control_n, control_n))
        for index in range(1, 21):
            if arm == "B":
                for n in (24, 20):
                    for member in (1, 2):
                        subset(f"stability{n}", index, member, (n, n, n))
            neg = _rank(pool["H"] + pool["A"], f"{prefix}/pseudo/{index}")
            pivot = len(pool["H"])
            writer.writerow(
                [
                    fit,
                    arm,
                    "pseudo",
                    index,
                    1,
                    "|".join(pool["T"]),
                    "|".join(neg[:pivot]),
                    "|".join(neg[pivot:]),
                ]
            )
    return out.getvalue().encode()


def _keys(groups):
    out, writer = _buffer("component scope index seed".split())
    for k in range(4):
        writer.writerow(["gene_tie", "all", k, MASTER + k])

    def write(kind, scope, count):
        for i in range(1, count + 1):
            writer.writerow([kind, scope, i, _digest(f"{MASTER}/{scope}/{kind}/{i}".encode())])

    for fit in sorted(set(k[0] for k in groups)):
        write("random_genes", fit, 100)
    write("donor_bootstrap", "all", 2000)
    write("pipeline_weights", "all", 200)
    return out.getvalue().encode()


@lru_cache(maxsize=1)
def _canonical():
    """Cache immutable UTF-8 byte strings. No expression values enter the split."""
    by_person, covariates = _map_samples()
    payload, groups = _build_main(by_person, covariates)
    payload["subsets.csv"] = _subsets(groups)
    payload["seeds.csv"] = _keys(groups)
    payload[LOCK_FILE] = "".join(
        f"{_digest(b)}  {n}\n" for n, b in sorted(payload.items())
    ).encode()
    return MappingProxyType(payload)


def generate():
    """Return an independent dictionary of checksummed fixture manifests."""
    return dict(_canonical())
