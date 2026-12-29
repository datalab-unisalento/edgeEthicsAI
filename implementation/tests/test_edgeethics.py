"""Unit and regression tests. Run:  python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from edgeethics import model as M  # noqa: E402
from edgeethics.confidence import decide, fairness_confidence  # noqa: E402
from edgeethics.diagnostics import (brier_score, delta_rate_ci, ece,  # noqa: E402
                                    end_state_rates, eo_gaps, flip_directions,
                                    mia_auc, noise_flips, recourse_costs, roc_auc)
from edgeethics.metrics import (disparity, group_harms, paired_cells,  # noqa: E402
                                spearman_rows)


class PairedCellsTest(unittest.TestCase):
    def test_cells_and_harm_sign(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        ref = np.array([1, 1, 1, 0, 0, 0, 1, 1])   # ref wrong on idx 3 (FN), 6, 7 (FP)
        cand = np.array([1, 0, 1, 0, 0, 0, 0, 0])  # cand wrong on idx 1 (FN), 7 is now correct
        g = np.zeros(8, dtype=int)
        cells = paired_cells(y, ref, cand, g, 1)
        # label 1: idx0 both right, idx1 only ref right (n10), idx2 both right, idx3 both wrong
        self.assertEqual(list(cells[0, 1]), [2, 1, 0, 1])
        # label 0: idx4,5 both right; idx6 ref wrong, cand right (n01); idx7 same (n01)
        self.assertEqual(list(cells[0, 0]), [2, 0, 2, 0])
        h_ref, h_cand = group_harms(cells, 1.0, 1.0)
        # candidate adds one FN out of 4 positives and removes two FPs out of 4 negatives
        self.assertAlmostEqual(h_cand[0] - h_ref[0], (1 / 4) - (2 / 4))

    def test_disparity_ignores_nan(self):
        self.assertAlmostEqual(disparity(np.array([0.1, np.nan, 0.3])), 0.2)

    def test_spearman_bounds_and_ties(self):
        A = np.array([[1.0, 2.0, 3.0, 4.0]])
        self.assertAlmostEqual(spearman_rows(A, A)[0], 1.0)
        self.assertAlmostEqual(spearman_rows(A, -A)[0], -1.0)
        # Average ranks break no ties by index: all-tied rows have zero variance
        self.assertAlmostEqual(spearman_rows(np.ones((1, 4)), A)[0], 0.0)
        self.assertAlmostEqual(spearman_rows(np.array([[0.0, 0.0, 1.0, 2.0]]),
                                             np.array([[0.0, 0.0, 1.0, 2.0]]))[0], 1.0)


class ModelTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(64, 6)).astype(np.float32)
        self.y = (self.X[:, 0] + 0.5 * self.X[:, 1] > 0).astype(np.uint8)
        self.params = M.train(self.X, self.y, hidden=8, epochs=5, seed=0)

    def test_gradxinput_matches_finite_difference(self):
        p64 = {k: v.astype(np.float64) for k, v in self.params.items()}
        x = self.X[:5].astype(np.float64)
        attr = M.gradxinput(self.params, x.astype(np.float32))
        eps = 1e-5
        for i in range(x.shape[0]):
            grad = np.zeros(x.shape[1])
            for j in range(x.shape[1]):
                xp, xm = x[i].copy(), x[i].copy()
                xp[j] += eps
                xm[j] -= eps
                pp = M.predict_proba(p64, xp[None, :])[0]
                pm = M.predict_proba(p64, xm[None, :])[0]
                grad[j] = (pp - pm) / (2 * eps)
            np.testing.assert_allclose(attr[i], grad * x[i], rtol=5e-2, atol=5e-4)

    def test_quantize_error_within_half_step(self):
        for bits in (8, 4):
            q = M.quantize(self.params, bits)
            deq = M.dequantize(q)
            for k in ("W1", "W2"):
                self.assertLessEqual(np.max(np.abs(deq[k] - self.params[k])),
                                     float(q[f"{k}_scale"]) / 2 + 1e-7)

    def test_prune_sparsity(self):
        pr = M.prune(self.params, 0.5)
        self.assertLessEqual(M.nonzero_fraction(pr), 0.55)
        self.assertTrue(np.array_equal(pr["b1"], self.params["b1"]))

    def test_candidate_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.npz")
            M.save_candidate(path, M.quantize(self.params, 8))
            loaded = M.load_candidate(path)
            np.testing.assert_allclose(loaded["W1"], M.dequantize(M.quantize(self.params, 8))["W1"])


class ConfidenceTest(unittest.TestCase):
    def test_worked_example_matches_paper(self):
        # Paper Example 2: 200 positives, 174 both right, 6 only ref, 4 only candidate.
        # Only the false-negative component matters here (w_FP = 0).
        cells = np.zeros((1, 2, 4), dtype=np.int64)
        cells[0, 1] = [174, 6, 4, 16]
        c200 = fairness_confidence(cells, eps_f=0.02, eta=0.0, w_fn=1.0, w_fp=0.0,
                                   draws=200_000, seed=1).conf
        cells[0, 1] = [1740, 60, 40, 160]
        c2000 = fairness_confidence(cells, eps_f=0.02, eta=0.0, w_fn=1.0, w_fp=0.0,
                                    draws=200_000, seed=1).conf
        self.assertAlmostEqual(c200, 0.75, delta=0.02)
        self.assertAlmostEqual(c2000, 0.98, delta=0.01)

    def test_frequentist_bound_is_reported(self):
        cells = np.zeros((2, 2, 4), dtype=np.int64)
        cells[0, 1] = [174, 6, 4, 16]
        cells[1, 1] = [100, 10, 10, 10]
        res = fairness_confidence(cells, eps_f=0.02, eta=0.02, draws=5_000, seed=2)
        self.assertGreater(res.freq_upper[0], 0.01)
        self.assertTrue(0.0 <= res.conf <= 1.0)

    def test_decision_rules(self):
        self.assertEqual(decide(0.97, 0.99, 0.05, 0.5, True, 1.0, 2.0)[0], "adopt")
        self.assertEqual(decide(0.97, 0.99, 0.05, 0.5, True, 3.0, 2.0)[0], "defer")
        self.assertEqual(decide(0.97, 0.99, 0.05, 0.5, False, 1.0, 2.0)[0], "defer")
        self.assertEqual(decide(0.0, 0.4, 0.05, 0.5, True, 1.0, 2.0, 0.8)[0], "reject or modify")
        # low joint confidence without evidence of a specific violation must defer
        self.assertEqual(decide(0.0, 0.9, 0.05, 0.5, True, 1.0, 2.0, 0.3)[0], "defer")
        self.assertEqual(decide(0.0, 0.4, 0.05, 0.5, True, 1.0, 2.0, 0.3)[0], "defer")


class DiagnosticsTest(unittest.TestCase):
    """Tests for the extended diagnostics (edgeethics/diagnostics.py)."""

    def setUp(self):
        import numpy as np
        self.np = np

    def test_ece_zero_for_perfect_calibration(self):
        np = self.np
        p = np.array([0.5, 0.5, 1.0, 1.0])
        y = np.array([0, 1, 1, 1])
        self.assertAlmostEqual(ece(y, p, bins=2), 0.0)

    def test_ece_detects_overconfidence(self):
        np = self.np
        p = np.full(100, 0.9)
        y = (np.arange(100) % 10 == 0).astype(int)   # base rate 0.1
        self.assertGreater(ece(y, p, bins=10), 0.7)

    def test_brier_bounds(self):
        np = self.np
        y = np.array([0, 1])
        self.assertAlmostEqual(brier_score(y, np.array([0.0, 1.0])), 0.0)
        self.assertAlmostEqual(brier_score(y, np.array([1.0, 0.0])), 1.0)

    def test_auc_matches_rank_construction(self):
        np = self.np
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(roc_auc(y, s), 1.0)
        # one inversion: member with score 0.2 below a non-member 0.8 -> 0.75
        s = np.array([0.1, 0.8, 0.2, 0.9])
        self.assertAlmostEqual(roc_auc(y, s), 0.75)
        # all scores tied -> 0.5
        self.assertAlmostEqual(roc_auc(y, np.full(4, 0.5)), 0.5)

    def test_flip_direction_decomposes_phi(self):
        np = self.np
        y = np.array([1, 1, 0, 0, 1, 0])
        ref = np.array([1, 0, 0, 1, 0, 0])      # ref wrong: idx1 (FN), idx3 (FP), idx4 (FN)
        cand = np.array([1, 0, 0, 0, 1, 1])     # idx3 fixed, idx4 fixed, idx5 added FP
        g = np.zeros(6, dtype=int)
        fl = flip_directions(y, ref, cand, g, 1)
        # to_harm = n10 share: idx5 only (1/6); to_benefit = n01 share: idx3, idx4 (2/6)
        self.assertAlmostEqual(fl["to_harm"][0], 1 / 6)
        self.assertAlmostEqual(fl["to_benefit"][0], 2 / 6)
        self.assertAlmostEqual(fl["added_fp"][0], 1 / 6)
        self.assertAlmostEqual(fl["added_fn"][0], 0.0)
        self.assertAlmostEqual(fl["recovered_fn"][0], 1 / 6)

    def test_end_state_rates_and_gaps(self):
        np = self.np
        y = np.array([1, 0, 1, 0])
        pred = np.array([0, 0, 1, 1])
        g = np.array([0, 0, 1, 1])
        fnr, fpr = end_state_rates(y, pred, g, 2)
        self.assertAlmostEqual(fnr[0], 1.0)
        self.assertAlmostEqual(fpr[0], 0.0)
        self.assertAlmostEqual(fnr[1], 0.0)
        self.assertAlmostEqual(fpr[1], 1.0)
        self.assertAlmostEqual(eo_gaps(fnr, fpr)[0], 1.0)

    def test_delta_rate_ci_brackets_the_point(self):
        np = self.np
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400).astype(np.uint8)
        ref = y.copy()
        cand = y.copy()
        cand[:40] = 0                      # candidate misses 40 positives the ref got
        g = (np.arange(400) % 2).astype(np.int64)
        ci = delta_rate_ci(y, ref, cand, g, 2, label=1, boot=500, seed=1)
        for k, lo, pt, hi in [(kk, ci["lo"][kk], ci["point"][kk], ci["hi"][kk]) for kk in (0, 1)]:
            self.assertLessEqual(lo - 1e-9, pt)
            self.assertLessEqual(pt, hi + 1e-9)
        self.assertGreater(ci["point"][0], 0.0)

    def test_recourse_percentile_cost_and_category_switch(self):
        np = self.np
        # feature 1 is numeric; features 2,3 are a one-hot category block.
        # The numeric feature has no weight, so only a proper category switch
        # (turning feature 2 off and 3 on) can reverse the refusal.
        params = {"W1": np.array([[0.0], [0.0], [-2.0], [2.0]], dtype=np.float32),
                  "b1": np.zeros(1, dtype=np.float32),
                  "W2": np.array([[1.0]], dtype=np.float32),
                  "b2": np.array([-0.5], dtype=np.float32)}
        X = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
        y = np.array([1, 1, 1], dtype=np.uint8)
        pred = np.array([0, 1, 0], dtype=np.uint8)            # idx0, idx2 wrongly refused
        spec = {"numeric": [(1, [0.2, 0.6, 1.0, 2.0], np.array([0.0, 0.5, 1.0, 2.0]))],
                "cat_blocks": [[2, 3]], "cat_cost": 1.0}
        out = recourse_costs(params, X, y, pred, np.zeros(3, dtype=int), 1, spec)
        self.assertEqual(out["n_refused"][0], 2)
        self.assertAlmostEqual(out["not_found"][0], 0.0)
        self.assertAlmostEqual(out["mean_cost"][0], 1.0)
        # A numeric-only change costs a percentile fraction of the training range
        params["W1"] = np.array([[0.0], [1.0], [0.0], [0.0]], dtype=np.float32)
        out2 = recourse_costs(params, X, y, pred, np.zeros(3, dtype=int), 1, spec)
        self.assertAlmostEqual(out2["mean_cost"][0], 0.5)    # two of four training rows lie in [0, 0.2]

    def test_recourse_not_found_is_reported(self):
        np = self.np
        params = {"W1": np.zeros((1, 1), dtype=np.float32),
                  "b1": np.zeros(1, dtype=np.float32),
                  "W2": np.array([[0.0]], dtype=np.float32),
                  "b2": np.array([-10.0], dtype=np.float32)}   # always refuses
        X = np.zeros((2, 1), dtype=np.float32)
        y = np.array([1, 1], dtype=np.uint8)
        pred = np.array([0, 0], dtype=np.uint8)
        spec = {"numeric": [(0, [1.0, 2.0], np.array([0.0, 0.5, 1.0, 2.0]))],
                "cat_blocks": [], "cat_cost": 1.0}
        out = recourse_costs(params, X, y, pred, np.zeros(2, dtype=int), 1, spec)
        self.assertAlmostEqual(out["not_found"][0], 1.0)
        self.assertTrue(np.isnan(out["mean_cost"][0]))

    def test_mia_auc_uses_loss_and_sees_memorized_members(self):
        np = self.np
        # members have low loss on their label, non-members high loss -> AUC 1
        params = {"W1": np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
                  "b1": np.zeros(2, dtype=np.float32),
                  "W2": np.array([[1.0], [-1.0]], dtype=np.float32),
                  "b2": np.zeros(1, dtype=np.float32)}
        X = np.array([[5.0, 0.0], [0.0, 5.0]])
        ym = np.array([1, 0], dtype=np.uint8)
        gm = np.array([0, 1])
        Xn = np.array([[0.0, 0.0], [0.0, 0.0]])
        yn = ym.copy()
        gn = np.array([0, 1])
        mia = mia_auc(params, X, ym, gm, Xn, yn, gn, 2)
        self.assertAlmostEqual(mia[0], 1.0)
        self.assertAlmostEqual(mia[1], 1.0)

    def test_noise_flips_only_numeric_features(self):
        np = self.np
        params = {"W1": np.array([[10.0], [0.0]], dtype=np.float32),
                  "b1": np.zeros(1, dtype=np.float32),
                  "W2": np.array([[1.0]], dtype=np.float32), "b2": np.array([0.0], dtype=np.float32)}
        X = np.array([[0.5, 1.0], [-0.5, 1.0]], dtype=np.float32)  # far from the boundary
        y = np.array([1, 0], dtype=np.uint8)
        out = noise_flips(params, X, y, np.zeros(2, dtype=int), 1, [0.05], [0])
        self.assertAlmostEqual(out["levels"]["sigma_0.05"]["flip_rate_group"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
