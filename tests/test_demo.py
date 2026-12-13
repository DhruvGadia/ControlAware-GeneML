"""Keep the README example in sync with the public numerical API."""

import unittest

from src.demo import example


class DemoTests(unittest.TestCase):
    def test_switch_at_second_cutoff(self):
        result = example()
        self.assertEqual(result["limiting_source"], ["A", "H"])
        self.assertEqual(result["weights"], [0.5, 0.5])
        self.assertEqual(result["minimum_inside"], 0.25)
        self.assertEqual(result["minimum_outside"], 0.50)
