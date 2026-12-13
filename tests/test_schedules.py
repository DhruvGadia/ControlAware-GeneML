"""Verify generated fixture schedules, role guards and manifest integrity."""

import csv
import hashlib
import io
import unittest
from collections import Counter, defaultdict

from src.design import Design, ExpressionSource, training
from src.fixtures import fixture_source
from src.schedules import ARMS, LOCK_FILE, _canonical, generate, synthetic_metadata


def rows(payload):
    yield from csv.DictReader(io.StringIO(payload.decode("utf8")))


class FrozenSchedules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = fixture_source()
        cls.payload = generate()
        cls.metadata = {r["gsm"]: r for r in synthetic_metadata()}
        cls.people = {r["donor_id"] for r in cls.metadata.values()}
        cls.fits = [
            f"r{i:02d}_f{j:02d}_d{k}" for i in range(1, 6) for j in range(1, 6) for k in (1, 2)
        ]
        cls.groups = defaultdict(dict)
        for r in rows(cls.payload["splits.csv"]):
            cls.groups[r["fit_id"], r["arm"]][r["gsm"]] = r

    def test_freeze_exact_regeneration(self):
        self.assertEqual(len(self.payload), 6)
        # Bypass the in-process memoization to verify deterministic generation.
        self.assertEqual(self.payload, dict(_canonical.__wrapped__()))
        self.assertEqual(len(self.fits), 50)
        self.assertEqual(len(self.groups), 300)
        self.assertEqual(sum(len(group) for group in self.groups.values()), 73_800)

    def test_role_boundaries_and_correct_tissue(self):
        self.assertEqual(len(self.metadata), 246)
        self.assertEqual(len(self.people), 148)
        for (fit, arm), block in self.groups.items():
            self.assertEqual(set(block), set(self.metadata))
            live = defaultdict(set)
            for gsm, r in block.items():
                person = r["donor_id"]
                self.assertEqual(
                    (person, r["tissue"]),
                    (self.metadata[gsm]["donor_id"], self.metadata[gsm]["tissue"]),
                )
                self.assertEqual(fit, f"r{int(r['repeat']):02d}_f{int(r['fold']):02d}_d{r['draw']}")
                self.assertEqual(r["arm"], arm)
                if r["role"] != "unused":
                    live[person].add(r["role"])
                if r["donor_set"] == "C":
                    self.assertEqual(r["role"], "calibration" if r["tissue"] == "T" else "unused")
                if r["donor_set"] == "spare":
                    self.assertEqual(r["role"], "unused")
            self.assertTrue(all(len(v) == 1 for v in live.values()), (fit, arm))
            t = [r for r in block.values() if r["role"] == "test"]
            pt = {r["donor_id"] for r in t if r["tissue"] == "T"}
            pa = {r["donor_id"] for r in t if r["tissue"] == "A"}
            self.assertEqual(pt, pa)
            self.assertIn(len(pt), (19, 20))
            self.assertEqual(sum(r["tissue"] == "H" for r in t), 10)
            self.assertEqual(sum(r["role"] == "calibration" for r in block.values()), 20)

    def test_every_donor_tested_once_in_each_outer_partition(self):
        for arm in ARMS:
            for repeat in range(1, 6):
                for draw in (1, 2):
                    counts = Counter()
                    for fold in range(1, 6):
                        block = self.groups[f"r{repeat:02d}_f{fold:02d}_d{draw}", arm]
                        counts.update(
                            {r["donor_id"] for r in block.values() if r["role"] == "test"}
                        )
                    self.assertEqual(counts, dict.fromkeys(self.people, 1))

    def test_identical_controls_roles_and_swaps(self):
        for fit in self.fits:
            b = self.groups[fit, "B"]
            role_ids = lambda rows, role: [g for g in rows if rows[g]["role"] == role]
            tests = role_ids(b, "test")
            c = role_ids(b, "calibration")
            ids = {}
            for arm in ARMS:
                q = self.groups[fit, arm]
                self.assertEqual(role_ids(q, "test"), tests)
                self.assertEqual(role_ids(q, "calibration"), c)
                self.assertEqual(
                    [r["donor_set"] for r in q.values()], [r["donor_set"] for r in b.values()]
                )
                ids[arm] = {
                    t: {g for g in q if q[g]["role"] == "train" and q[g]["tissue"] == t}
                    for t in "THA"
                }
                self.assertEqual(len(ids[arm]["T"]), 29)
                self.assertEqual(ids[arm]["T"], ids["A-H"]["T"])
            self.assertEqual(ids["A-H"]["H"], ids["B"]["H"])
            self.assertEqual(ids["A-independent"]["A"], ids["B"]["A"])
            self.assertEqual(len(set(self.source.design.role(fit, "B", "train").ids)), 87)
            people = lambda gs: {b[g]["donor_id"] for g in gs}
            p = people(ids["B"]["T"])
            q = people(ids["B"]["A"])
            self.assertEqual(p, people(ids["A-paired"]["A"]))
            self.assertTrue(p.isdisjoint(q))
            for t, n1, n2 in (("H", 14, 15), ("A", 15, 14)):
                x, y = ids["B-H14"][t], ids["B-H15"][t]
                self.assertEqual((len(x), len(y)), (n1, n2))
                self.assertTrue(x.isdisjoint(y))
                self.assertEqual(x | y, ids["B"][t])
            if fit.endswith("1"):
                other = self.groups[fit[:-1] + "2", "B"]
                self.assertEqual(role_ids(other, "test"), tests)
                self.assertEqual(role_ids(other, "calibration"), c)
                for gsm, r in b.items():
                    state = r["donor_set"]
                    self.assertEqual(
                        other[gsm]["donor_set"], {"P": "Q", "Q": "P"}.get(state, state)
                    )

    def test_all_fit_signatures(self):
        seen = set()
        for summary in rows(self.payload["fit_summary.csv"]):
            k = (summary["fit_id"], summary["arm"])
            self.assertNotIn(k, seen)
            seen.add(k)
            block = self.groups[k]
            ids = self.source.design.role(*k, "train").ids
            sig = hashlib.sha256("".join(g + "\n" for g in ids).encode()).hexdigest()
            self.assertEqual(sig, summary["ordered_train_gsms_sha256"])
            self.assertEqual(
                len({block[g]["donor_id"] for g in ids}), int(summary["n_train_people"])
            )
        self.assertEqual(seen, set(self.groups))

    def test_reserved_and_incomplete_id_guards(self):
        source = self.source
        d = source.design
        for (fit, arm), block in self.groups.items():
            role = d.role(fit, arm, "train")
            expected = tuple(g for g, r in block.items() if r["role"] == "train")
            self.assertEqual(role.ids, expected)
            frame = source._frame.loc[list(role.ids)].copy()
            for bad in (frame.iloc[:0], frame.iloc[1:], frame.iloc[::-1]):
                with self.assertRaises(ValueError):
                    training(d, role, bad)
            for other in ("test", "calibration", "unused"):
                outsider = next(g for g, r in block.items() if r["role"] == other)
                frame.index = (outsider, *role.ids[1:])
                with self.assertRaises(ValueError):
                    training(d, role, frame)
        with self.assertRaises(KeyError):
            d.role("r06_f01_d1", "B", "train")
        with self.assertRaises(KeyError):
            d.role(self.fits[0], "unrecognized", "train")

    def test_subsets_stay_in_training_and_preserve_source_sizes(self):
        seen = set()
        counts = Counter()
        for r in rows(self.payload["subsets.csv"]):
            fit, arm, kind = r["fit_id"], r["arm"], r["component"]
            key = (fit, arm, kind, int(r["index"]), int(r["member"]))
            self.assertNotIn(key, seen)
            seen.add(key)
            block = self.groups[fit, arm]
            pools = {t: r[t + "_gsms"].split("|") for t in "THA"}
            ids = sum(pools.values(), [])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(block[g]["role"] == "train" for g in ids))
            self.assertEqual(len({block[g]["donor_id"] for g in ids}), len(ids))
            if kind == "pseudo":
                self.assertEqual(set(ids), {g for g, x in block.items() if x["role"] == "train"})
                self.assertTrue(all(block[g]["tissue"] == "T" for g in pools["T"]))
                size = {"B": (29, 29, 29), "B-H14": (29, 14, 15), "B-H15": (29, 15, 14)}[arm]
            else:
                self.assertTrue(all(block[g]["tissue"] == t for t in pools for g in pools[t]))
                if kind.startswith("stability"):
                    self.assertEqual(arm, "B")
                    self.assertIn(key[-1], (1, 2))
                    size = (int(kind[-2:]),) * 3
                else:
                    self.assertEqual(kind, "m1")
                    size = (20, 20, 20) if arm == "B" else (20, 10, 10)
            self.assertEqual(tuple(map(len, pools.values())), size)
            counts[fit, arm, kind] += 1
        for fit in self.fits:
            for arm in ("B", "B-H14", "B-H15"):
                self.assertEqual(counts[fit, arm, "m1"], 300 if fit.startswith("r01") else 100)
                self.assertEqual(counts[fit, arm, "pseudo"], 20)
            for kind in ("stability24", "stability20"):
                self.assertEqual(counts[fit, "B", kind], 40)
        self.assertEqual(len(seen), 28_000)

    def test_match_cardinality_and_covariates(self):
        # Independent augmenting-path check of the age-ordered matching routine.
        used = defaultdict(lambda: {"H": set(), "A": set()})

        def valid(h, a):
            h, a = self.metadata[h], self.metadata[a]
            return (
                h["sex"] == a["sex"]
                and h["location"] == a["location"]
                and abs(int(h["age"]) - int(a["age"])) <= 5
            )

        for r in rows(self.payload["matching.csv"]):
            f = r["fit_id"]
            self.assertTrue(valid(r["H_gsm"], r["A_gsm"]))
            for t in ("H", "A"):
                gsm = r[t + "_gsm"]
                entry = self.groups[f, "B"][gsm]
                self.assertEqual((entry["role"], entry["tissue"]), ("train", t))
                self.assertEqual(r[t + "_donor"], entry["donor_id"])
                self.assertNotIn(gsm, used[f][t])
                used[f][t].add(gsm)
        for fit in self.fits:
            block = self.groups[fit, "B"]
            h, a = (
                [g for g in block if block[g]["tissue"] == t and block[g]["role"] == "train"]
                for t in ("H", "A")
            )
            partners = {}

            def augment(x, visited):
                for y in a:
                    if y in visited or not valid(x, y):
                        continue
                    visited.add(y)
                    if y not in partners or augment(partners[y], visited):
                        partners[y] = x
                        return True
                return False

            self.assertEqual(sum(augment(x, set()) for x in h), len(used[fit]["H"]))

    def test_seed_counts_and_uniqueness(self):
        keys = list(rows(self.payload["seeds.csv"]))
        self.assertEqual(
            Counter(r["component"] for r in keys),
            dict(random_genes=5000, donor_bootstrap=2000, pipeline_weights=200, gene_tie=4),
        )
        self.assertEqual(len({r["seed"] for r in keys}), len(keys))

    def test_modified_manifest_refused(self):
        changed = generate()
        changed["splits.csv"] = changed["splits.csv"].replace(b",test,", b",train,", 1)
        with self.assertRaisesRegex(ValueError, "checksum"):
            Design(changed)
        # Updating the lock cannot authorize a custom cohort or altered assignments.
        changed[LOCK_FILE] = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in sorted(changed.items())
            if name != LOCK_FILE
        ).encode()
        with self.assertRaisesRegex(ValueError, "generated synthetic schedule"):
            Design(changed)
        self.assertEqual(self.payload, generate())

    def test_source_boundary(self):
        source = self.source
        with self.assertRaises(PermissionError):
            ExpressionSource(source.design, source._frame, "real", source.fingerprint)
        with self.assertRaisesRegex(ValueError, "SIM fixture rows"):
            ExpressionSource(
                source.design, source._frame.iloc[::-1], "synthetic", source.fingerprint
            )
        with self.assertRaises(AttributeError):
            source.mode = "real"


if __name__ == "__main__":
    unittest.main()
