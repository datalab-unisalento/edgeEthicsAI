"""Model-level diagnostics beyond the paired requirements (paper P3).

The requirements that enter Conf(c) are paired and per group (Sec. 06).
These diagnostics complement them and are also reported per group, so a
reader can see how a candidate differs, not only whether the requirements
hold:

    calibration     Brier score and expected calibration error (ECE)
    threshold-free  ROC-AUC, selection rate, end-state FNR/FPR and the
                    equalized-odds gaps across groups
    flip direction  which side of the decision changed: n10 = reference only
                    correct (benefit -> harm), n01 = candidate only correct
                    (harm -> benefit), reported per group and label
    recourse        cost of reversing the decision on wrongly refused
                    people, R^FN_g of eq. (recourse)
    privacy         loss-threshold membership-inference attack AUC (stored, not decided on)
    robustness      decision flip rate under Gaussian input noise

Recourse, privacy and robustness are properties of the model weights and
the inputs, not of the device that computed them: the candidate weights
are the same copy on every board. They are therefore computed once, from
the stored per-example outputs and the same model files the boards ran,
and reported for every device run.
"""
from __future__ import annotations

import numpy as np

from .model import predict_proba


# ----------------------------------------------------------------- calibration
def brier_score(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean squared error of the probability for Y=1."""
    return float(np.mean((proba - np.asarray(y)) ** 2))


def ece(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins.

    Bins are formed on predicted probability quantiles so that every bin has
    the same count; ECE is the weighted mean of |mean(p) - frequency(y=1)|.
    """
    p = np.asarray(proba, dtype=np.float64)
    y = np.asarray(y)
    if p.size == 0:
        return float("nan")
    edges = np.quantile(p, np.linspace(0.0, 1.0, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if not m.any():
            continue
        total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


# -------------------------------------------------------------- threshold-free
def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC by the Mann-Whitney statistic, with ties given average ranks."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    if not y.any() or y.all():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:                       # ties share the average rank
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = int(y.sum()), int(s.size - y.sum())
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def selection_rates(pred: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    """P(y_hat = 1 | g) per group (demographic-parity end state)."""
    out = np.full(G, np.nan)
    for k in range(G):
        m = g == k
        if m.any():
            out[k] = float(np.asarray(pred)[m].mean())
    return out


def end_state_rates(y: np.ndarray, pred: np.ndarray, g: np.ndarray, G: int):
    """Per-group end-state (FNR_g, FPR_g) for one model.

    Separate from Delta^F_g, which is the paired change; the end-state
    values give the equalized-odds gaps Disp_FN and Disp_FP of a model.
    """
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    fnr = np.full(G, np.nan)
    fpr = np.full(G, np.nan)
    for k in range(G):
        m = g == k
        n1, n0 = int((m & y).sum()), int((m & ~y).sum())
        if n1:
            fnr[k] = float((m & y & ~pred).sum() / n1)
        if n0:
            fpr[k] = float((m & ~y & pred).sum() / n0)
    return fnr, fpr


def eo_gaps(fnr: np.ndarray, fpr: np.ndarray):
    """End-state equalized-odds gaps (max - min across groups) per label."""
    fn = fnr[~np.isnan(fnr)]
    fp = fpr[~np.isnan(fpr)]
    return (float(fn.max() - fn.min()) if fn.size else float("nan"),
            float(fp.max() - fp.min()) if fp.size else float("nan"))


# -------------------------------------------------------------- flip direction
def flip_directions(y: np.ndarray, ref_pred: np.ndarray, cand_pred: np.ndarray,
                    g: np.ndarray, G: int) -> dict:
    """Per group: share of members whose decision moved from correct to wrong
    (n10, benefit -> harm) and from wrong to correct (n01, harm -> benefit),
    each also split by label so that added FN and added FP are visible.

    Phi_g = to_harm_g + to_benefit_g, so this decomposes the flip rate.
    """
    y = np.asarray(y).astype(bool)
    ref = np.asarray(ref_pred).astype(bool)
    cand = np.asarray(cand_pred).astype(bool)
    ref_ok, cand_ok = ref == y, cand == y
    n10 = ref_ok & ~cand_ok        # only reference correct
    n01 = ~ref_ok & cand_ok        # only candidate correct
    out = {"to_harm": {}, "to_benefit": {}, "added_fn": {}, "added_fp": {},
           "recovered_fn": {}, "recovered_fp": {}}
    for k in range(G):
        m = g == k
        if not m.any():
            continue
        out["to_harm"][k] = float((n10 & m).mean())
        out["to_benefit"][k] = float((n01 & m).mean())
        out["added_fn"][k] = float((n10 & m & y).mean())
        out["added_fp"][k] = float((n10 & m & ~y).mean())
        out["recovered_fn"][k] = float((n01 & m & y).mean())
        out["recovered_fp"][k] = float((n01 & m & ~y).mean())
    return out


# ------------------------------------------------------------------ recourse
def _percentile_cost(sorted_train: np.ndarray, x_j: float, x_prime_j: np.ndarray) -> np.ndarray:
    """Empirical-CDF percentile shift |F_j(x'_j) - F_j(x_j)| in [0, 1]."""
    n = sorted_train.size
    lo = np.minimum(x_j, x_prime_j)
    hi = np.maximum(x_j, x_prime_j)
    return (np.searchsorted(sorted_train, hi, side="right")
            - np.searchsorted(sorted_train, lo, side="left")) / float(n)


def recourse_costs(params: dict, X: np.ndarray, y: np.ndarray, pred: np.ndarray,
                   g: np.ndarray, G: int, spec: dict, threshold: float = 0.5) -> dict:
    r"""Bounded one- and two-change recourse on wrongly refused people, eq. (recourse).

    For every wrongly refused example (y = 1, y_hat = 0), we enumerate feasible
    changes of at most two actionable items and keep the cheapest accepted
    counterfactual. Cost is in magnitude units, following \citet{ustun2019recourse}:
    a numeric change costs the empirical percentile shift |F_j(x'_j) - F_j(x_j)|
    of the training distribution, and a categorical switch (turning the current
    one-hot off and another on in the same block) costs 1. Single-feature L0
    cost cannot show growth: a single change has cost 1 by construction.

    `spec` holds `numeric` (list of (index, grid of candidate values, sorted
    training column)), `cat_blocks` (list of lists of one-hot indices) and
    `cat_cost` (cost of one category switch). If no accepted counterfactual is
    found within the enumerated grid, the example is counted in `not_found`,
    so `mean_cost` covers found counterfactuals only.
    """
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    refused = np.where(y & ~pred)[0]
    X = np.asarray(X, dtype=np.float64)
    numeric, cat_blocks = spec["numeric"], spec["cat_blocks"]
    cat_cost = float(spec.get("cat_cost", 1.0))
    out = {"mean_cost": {}, "not_found": {}, "n_refused": {}, "max_cost": {}}
    for k in range(G):
        idx = refused[g[refused] == k]
        out["n_refused"][k] = int(idx.size)
        if idx.size == 0:
            out["mean_cost"][k] = float("nan")
            out["not_found"][k] = float("nan")
            out["max_cost"][k] = float("nan")
            continue
        costs, misses = [], 0
        for i in idx:
            x = X[i]
            # Build single changes and their costs: (cost, tie-break, x')
            options = []  # list of (cost, magnitude, list of (index, value) changes)
            for j, grid, sorted_tr in numeric:
                shifts = _percentile_cost(sorted_tr, x[j], np.asarray(grid))
                for v, c in zip(grid, shifts):
                    if c > 1e-9:
                        options.append((c, abs(v - x[j]), [(j, float(v))]))
            for block in cat_blocks:
                cur = int(np.argmax(x[block]))
                for b, j2 in enumerate(block):
                    if b == cur and x[j2] > 0.5:
                        continue
                    changes = [(j2, 1.0)]
                    if x[block].max() > 0.5:
                        changes.insert(0, (block[cur], 0.0))
                    options.append((cat_cost, 1.0, changes))
            # Two simultaneous changes, with additive cost
            n_single = len(options)
            for a in range(n_single):
                for b in range(a + 1, n_single):
                    c1, m1, ch1 = options[a]
                    c2, m2, ch2 = options[b]
                    if set(j for j, _ in ch1) & set(j for j, _ in ch2):
                        continue
                    options.append((c1 + c2, m1 + m2, ch1 + ch2))
            # Batch evaluate all options through the candidate's forward pass
            C = np.repeat(x[None, :], len(options), axis=0)
            for oi, (_, _, changes) in enumerate(options):
                for j, v in changes:
                    C[oi, j] = v
            p = predict_proba(params, C)
            ok = np.where(p >= threshold)[0]
            if ok.size == 0:
                misses += 1
                continue
            accepted = [(options[q][0], options[q][1]) for q in ok]
            costs.append(min(accepted)[0])
        out["mean_cost"][k] = float(np.mean(costs)) if costs else float("nan")
        out["not_found"][k] = misses / idx.size
        out["max_cost"][k] = float(np.max(costs)) if costs else float("nan")
    return out


# -------------------------------------------------------------------- privacy
def mia_auc(params: dict, X_members: np.ndarray, y_members: np.ndarray, g_members: np.ndarray,
            X_non: np.ndarray, y_non: np.ndarray, g_non: np.ndarray, G: int) -> dict:
    r"""Per-group membership-inference attack AUC (loss-threshold attack).

    Members are the training split, non-members the held-out confirmation
    set. Following \citet{yeom2018privacy}, the attack scores an example by
    the negative cross-entropy loss of the model on its true label, so that
    a memorized example (low loss) gets a high score. Scoring by P(Y=1)
    instead would conflate base rate with memorization. The reported AUC is
    the probability that a random member's score exceeds a random
    non-member's, per group; it measures leakage of these weights, not of
    the compression procedure.
    """
    def neg_loss(X, y):
        p = np.clip(predict_proba(params, X), 1e-12, 1.0 - 1e-12)
        y = np.asarray(y, dtype=np.float64)
        return y * np.log(p) + (1.0 - y) * np.log(1.0 - p)  # negative loss

    s_m, s_n = neg_loss(X_members, y_members), neg_loss(X_non, y_non)
    out = {}
    for k in range(G):
        m, n = g_members == k, g_non == k
        if not m.any() or not n.any():
            continue
        y = np.concatenate([np.ones(int(m.sum())), np.zeros(int(n.sum()))])
        out[k] = roc_auc(y, np.concatenate([s_m[m], s_n[n]]))
    return out


# ----------------------------------------------------------------- robustness
def noise_flips(params: dict, X: np.ndarray, y: np.ndarray, g: np.ndarray, G: int,
                sigmas: list, numeric_cols: list, seed: int = 0) -> dict:
    """Per group, per noise level: share of decisions that change under
    Gaussian input noise (sigma in standardized units) relative to the clean
    decision of the same model, and the model's accuracy loss under noise.
    Noise goes on numeric features only: perturbing one-hot columns would
    produce impossible inputs. A self-consistency diagnostic for the shift
    term nu of eq. (vardecomp); it perturbs inputs, it does not simulate a
    population shift.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    clean = predict_proba(params, X) >= 0.5
    acc_clean = float((clean == np.asarray(y).astype(bool)).mean())
    out = {"accuracy_clean": acc_clean, "levels": {}}
    for s in sigmas:
        Xs = X.copy()
        Xs[:, numeric_cols] += rng.normal(0.0, s, (X.shape[0], len(numeric_cols)))
        pred = predict_proba(params, Xs.astype(np.float32)) >= 0.5
        flips = pred != clean
        out["levels"][f"sigma_{s}"] = {
            "flip_rate_group": {k: (float(flips[g == k].mean()) if (g == k).any() else float("nan"))
                                for k in range(G)},
            "accuracy_loss": acc_clean - float((pred == np.asarray(y).astype(bool)).mean()),
        }
    return out


# ------------------------------------------------------------------ bootstrap
def delta_rate_ci(y: np.ndarray, ref_pred: np.ndarray, cand_pred: np.ndarray,
                  g: np.ndarray, G: int, label: int, boot: int = 2000,
                  seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap interval of the paired rate change

        Delta_g = P(cand wrong | g, y=label) - P(ref wrong | g, y=label),

    i.e. Delta FNR_g for label = 1 and Delta FPR_g for label = 0, over
    bootstrap resamples within each (group, label) cell.
    """
    y = np.asarray(y).astype(bool)
    ref = np.asarray(ref_pred).astype(bool)
    cand = np.asarray(cand_pred).astype(bool)
    rng = np.random.default_rng(seed)
    want = y == bool(label)
    ref_w, cand_w = (ref != y) & want, (cand != y) & want
    lo, hi, point = {}, {}, {}
    for k in range(G):
        idx = np.where(want & (g == k))[0]
        n = idx.size
        if n == 0:
            continue
        point[k] = float((cand_w[idx].sum() - ref_w[idx].sum()) / n)
        if n < 2:
            lo[k] = hi[k] = point[k]
            continue
        stats = np.empty(boot)
        for b in range(boot):
            j = rng.integers(0, n, n)
            stats[b] = (cand_w[idx[j]].sum() - ref_w[idx[j]].sum()) / n
        lo[k] = float(np.quantile(stats, alpha / 2))
        hi[k] = float(np.quantile(stats, 1 - alpha / 2))
    return {"point": point, "lo": lo, "hi": hi, "label": label}
