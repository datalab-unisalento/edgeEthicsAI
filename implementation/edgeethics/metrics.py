"""Paired, per-group harm measures for a reference model and a candidate (paper Sec. 06, L1).

Every quantity is computed from the four paired cells of each (group, label):

    n11: both correct     n10: only reference correct
    n01: only candidate correct     n00: both wrong

For label Y=1 the wrong-prediction rate of a model is its false-negative rate,
for Y=0 its false-positive rate. Hence, with N_{g,y} the group-label size,

    Delta FNR_g = (n10 - n01) / N_{g,1},   Delta FPR_g = (n10 - n01) / N_{g,0}.

The harm vector is never summed across dimensions or groups; `disparity` and
`flip_rate` are reported as separate diagnostics.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .model import forward

CELL_NAMES = ("n11", "n10", "n01", "n00")


def paired_cells(y: np.ndarray, ref_pred: np.ndarray, cand_pred: np.ndarray,
                 group: np.ndarray, n_groups: int) -> np.ndarray:
    """Counts array of shape (n_groups, 2, 4): [group, label y, cell]."""
    y = np.asarray(y).astype(bool)
    ref_ok = np.asarray(ref_pred).astype(bool) == y
    cand_ok = np.asarray(cand_pred).astype(bool) == y
    cells = np.zeros((n_groups, 2, 4), dtype=np.int64)
    masks = (ref_ok & cand_ok, ref_ok & ~cand_ok, ~ref_ok & cand_ok, ~ref_ok & ~cand_ok)
    for g in range(n_groups):
        in_g = group == g
        for label in (0, 1):
            sel = in_g & (y == bool(label))
            for c, m in enumerate(masks):
                cells[g, label, c] = int(np.sum(m & sel))
    return cells


def group_error_rates(cells: np.ndarray):
    """Return (ref_err, cand_err) of shape (n_groups, 2): wrong rate by label.

    The reference is wrong in n00 + n01; the candidate in n00 + n10.
    Empty group-label cells give NaN.
    """
    n = cells.sum(axis=2).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_err = np.where(n > 0, (cells[..., 3] + cells[..., 2]) / n, np.nan)
        cand_err = np.where(n > 0, (cells[..., 3] + cells[..., 1]) / n, np.nan)
    return ref_err, cand_err


def group_harms(cells: np.ndarray, w_fn: float = 1.0, w_fp: float = 1.0):
    """Harm H_g(m) = w_FN FNR_g + w_FP FPR_g for the reference and the candidate.

    Returns (H_ref, H_cand), each of shape (n_groups,).
    """
    ref_err, cand_err = group_error_rates(cells)
    return (w_fn * ref_err[:, 1] + w_fp * ref_err[:, 0],
            w_fn * cand_err[:, 1] + w_fp * cand_err[:, 0])


def disparity(harm: np.ndarray) -> float:
    """End-state disparity Disp(m) = max_g H_g - min_g H_g (NaN groups ignored)."""
    h = harm[~np.isnan(harm)]
    return float(h.max() - h.min()) if h.size else float("nan")


def flip_rate(ref_pred: np.ndarray, cand_pred: np.ndarray, group: np.ndarray,
              n_groups: int) -> np.ndarray:
    """Phi_g: share of group-g members whose decision changes (all labels)."""
    flips = np.asarray(ref_pred) != np.asarray(cand_pred)
    out = np.full(n_groups, np.nan)
    for g in range(n_groups):
        m = group == g
        if m.any():
            out[g] = flips[m].mean()
    return out


def group_sizes(y: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Array (n_groups, 2): number of members per group and label."""
    out = np.zeros((n_groups, 2), dtype=np.int64)
    y = np.asarray(y)
    for g in range(n_groups):
        for label in (0, 1):
            out[g, label] = int(np.sum((group == g) & (y == label)))
    return out


def _average_ranks_rows(A: np.ndarray) -> np.ndarray:
    """Row-wise average ranks (1..d); tied entries share their mean rank.

    With many features, the pairwise-matrix construction would cost O(n d^2)
    memory, so ties are resolved with scipy's rankdata (method 'average',
    row-wise), which gives exactly these ranks in O(n d log d).
    """
    A = np.asarray(A, dtype=np.float64)
    return rankdata(A, method="average", axis=1)


def spearman_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise Spearman rank correlation, with average ranks for ties.

    Gradient-times-input attributions on one-hot inputs have many exact zeros;
    tie-breaking by index would inflate agreement. This returns a correlation
    in [-1, 1]; mapping it to the [0, 1] scale of Agr is a separate choice.
    """
    ra, rb = _average_ranks_rows(A), _average_ranks_rows(B)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    denom = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, (ra * rb).sum(axis=1) / denom, 0.0)


def comprehensiveness_faithful(params: dict, X: np.ndarray, attr: np.ndarray,
                               k: int, tau: float) -> np.ndarray:
    """Per-example indicator that removing the top-k attributed features lowers
    the predicted-class probability by at least `tau`.

    Removed features are set to 0, the training mean of the standardized inputs.
    This is an operational faithfulness check, not a canonical metric.
    """
    p = forward(params, X)[0]
    top = np.argsort(-np.abs(attr), axis=1)[:, :k]
    X2 = X.copy()
    rows = np.arange(X.shape[0])[:, None]
    X2[rows, top] = 0.0
    p2 = forward(params, X2)[0]
    pred_class = p >= 0.5
    drop = np.where(pred_class, p - p2, p2 - p)
    return (drop >= tau).astype(np.uint8)
