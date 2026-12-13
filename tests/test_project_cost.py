"""No data or timing files needed for planning tests."""

from unittest import TestCase

from src.project_cost import compare, schedule


class BenchmarkAccounting(TestCase):
    def test_schedule(self):
        jobs, totals = schedule()
        self.assertEqual(sum(jobs.values()), 47580)
        self.assertEqual(totals["prediction_rows_by_threshold_if_feasible"], 94710 * 246 // 5)
        self.assertEqual(totals["stability_pairs"], 2000)
        self.assertEqual(sum(n for (a, s), n in jobs.items() if s.method == "random"), 30000)
        self.assertEqual(sum(n for (a, s), n in jobs.items() if s.method == "pseudo"), 3000)

    def test_detect_missing_or_different_payloads(self):
        header = {
            "environment": {},
            "input_sha": "x",
            "split_sha": "y",
            "fixture_seed": 1,
            "infeasible": {},
        }

        def sample(digests):
            return {}, {}, digests, header

        a = sample({("model", "m2"): "hash"})
        self.assertTrue(compare(a, a)["equivalent_sample"])
        for changed in ({}, {("model", "m2"): "unexpected"}):
            self.assertFalse(compare(a, sample(changed))["equivalent_sample"])
