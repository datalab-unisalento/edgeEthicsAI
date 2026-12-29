"""Tests on a tiny in-memory fixture (not paper data). Run: python3 -m unittest analysis/scripts/test_bubble_plots.py"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bubble_plots as B  # noqa: E402


class BubbleTest(unittest.TestCase):
    def setUp(self):
        self.csv = ("id,dimension,role,deployment\n"
                    "1,Fairness & bias;Privacy & data protection,R1,Edge / IoT / embedded\n"
                    "2,Fairness & bias,R1,Cloud / server\n"
                    "3,Privacy & data protection,R5,Mobile & wearable\n"
                    "4,Fairness & bias,R2,Microcontrollers / TinyML\n")
        f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        f.write(self.csv)
        f.close()
        self.path = f.name

    def tearDown(self):
        os.unlink(self.path)

    def test_load_counts_multilabel(self):
        rows = B.load(self.path)
        obs, exp = B.crosstab(rows, "role", B.ROLES)
        self.assertEqual(obs[("Fairness & bias", "R1")], 2)
        self.assertEqual(obs[("Privacy & data protection", "R5")], 1)
        self.assertEqual(obs[("Privacy & data protection", "R1")], 1)

    def test_expected_is_independence_baseline(self):
        rows = B.load(self.path)
        _, exp = B.crosstab(rows, "role", B.ROLES)
        # fairness in 3 of 4 papers, R1 in 2 of 4: E = 4 * 0.75 * 0.5
        self.assertAlmostEqual(exp[("Fairness & bias", "R1")], 1.5)

    def test_below_half_rule(self):
        flags = B.below_half({("a", "x"): 1, ("a", "y"): 5}, {("a", "x"): 4.0, ("a", "y"): 4.0})
        self.assertTrue(flags[("a", "x")])
        self.assertFalse(flags[("a", "y")])

    def test_rejects_unknown_labels(self):
        bad = self.csv.replace("R5", "R9")
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(bad)
        with self.assertRaises(ValueError):
            B.load(self.path)

    def test_tikz_has_one_circle_per_nonzero_cell(self):
        rows = B.load(self.path)
        obs, exp = B.crosstab(rows, "role", B.ROLES)
        src = B.bubble_tikz("role", obs, exp, B.ROLES, B.ROLES)
        self.assertEqual(src.count("circle ("), sum(1 for v in obs.values() if v > 0))


if __name__ == "__main__":
    unittest.main()
