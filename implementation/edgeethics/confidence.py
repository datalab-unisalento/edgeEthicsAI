"""Confidence Conf(c) and the three-way decision of the paper (Sec. 06, L4-L5).

Bayesian part: for each group g and label y, the four paired cells follow a
Dirichlet posterior with a Jeffreys-type prior (0.5 per cell), as in
analysis/scripts/toy_confidence.py. Each posterior draw gives a joint value of
every fairness requirement, so Conf(c) is the posterior probability that all of
them hold at once:

    Delta^F_g(c) <= eps_F  for every group g            (non-pejorative, eq. nonpej)
    Disp(m_c) <= Disp(m_ref) + eta                      (weak disparity, eq. disp)

Frequentist comparison: a one-sided paired normal bound on Delta FNR_g
(McNemar-type standard error), reported next to the posterior for each group.

Explanation requirements (agreement, faithfulness) are checked on the same
examples by their point estimate and a bootstrap interval; they are not part of
the Dirichlet posterior (a limitation stated in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np


@dataclass
class ConfResult:
    conf: float                                              # P(all fairness requirements | data)
    p_nonpej: float                                          # P(Delta^F_g <= eps_F for all g | data)
    p_disp: float                                            # P(Disp(m_c) <= Disp(m_ref)+eta | data)
    per_group_p_leq_eps: dict = field(default_factory=dict)  # P(Delta^F_g <= eps_F | data)
    max_p_violation: float = 0.0                             # max_k P(single requirement k violated)
    freq_upper: dict = field(default_factory=dict)           # one-sided paired bound on Delta FNR_g


def _posterior_cells(cells: np.ndarray, draws: int, rng: np.random.Generator,
                     prior: float) -> np.ndarray:
    """Dirichlet draws of shape (draws, n_groups, 2, 4) over cells of each (group, label)."""
    n_groups = cells.shape[0]
    out = np.empty((draws, n_groups, 2, 4))
    for g in range(n_groups):
        for label in (0, 1):
            alpha = cells[g, label].astype(float) + prior
            out[:, g, label, :] = rng.dirichlet(alpha, size=draws)
    return out


def fairness_confidence(cells: np.ndarray, eps_f: float, eta: float,
                        w_fn: float = 1.0, w_fp: float = 1.0,
                        delta: float = 0.05, draws: int = 200_000,
                        prior: float = 0.5, seed: int = 1) -> ConfResult:
    """Conf(c) for the fairness requirements from paired cells of shape (G, 2, 4)."""
    rng = np.random.default_rng(seed)
    p = _posterior_cells(cells, draws, rng, prior)            # (B, G, label, cell)
    # Cell order (n11, n10, n01, n00). Reference is wrong in n00+n01,
    # candidate in n00+n10, for each label.
    ref_wrong = p[..., 3] + p[..., 2]                         # (B, G, 2)
    cand_wrong = p[..., 3] + p[..., 1]
    ref_harm = w_fn * ref_wrong[..., 1] + w_fp * ref_wrong[..., 0]   # label 1 -> FNR, label 0 -> FPR
    cand_harm = w_fn * cand_wrong[..., 1] + w_fp * cand_wrong[..., 0]
    delta_h = cand_harm - ref_harm                            # (B, G)
    nonpej = np.all(delta_h <= eps_f, axis=1)
    disp_ref = ref_harm.max(axis=1) - ref_harm.min(axis=1)
    disp_cand = cand_harm.max(axis=1) - cand_harm.min(axis=1)
    disp_ok = disp_cand <= disp_ref + eta
    joint = nonpej & disp_ok

    per_group = {g: float(np.mean(delta_h[:, g] <= eps_f)) for g in range(cells.shape[0])}
    # Rejection rests on a specific requirement being likely violated, not on
    # the joint confidence falling (eq. (assure) on the framework paper).
    max_p_viol = max([1.0 - v for v in per_group.values()]
                     + [1.0 - float(nonpej.mean()), 1.0 - float(disp_ok.mean())])
    z = NormalDist().inv_cdf(1.0 - delta)
    freq = {}
    for g in range(cells.shape[0]):
        n = float(cells[g, 1].sum())
        if n == 0:
            freq[g] = float("nan")
            continue
        n10, n01 = float(cells[g, 1, 1]), float(cells[g, 1, 2])
        d = (n10 - n01) / n
        se = np.sqrt(max((n10 + n01) - (n10 - n01) ** 2 / n, 0.0)) / n
        freq[g] = float(d + z * se)
    return ConfResult(conf=float(joint.mean()), p_nonpej=float(nonpej.mean()),
                      p_disp=float(disp_ok.mean()), per_group_p_leq_eps=per_group,
                      max_p_violation=float(max_p_viol), freq_upper=freq)


def decide(conf_lo: float, conf_hi: float, delta: float, delta_prime: float,
           guards_ok: bool, energy_cand: float, energy_ref: float,
           max_p_violation: float = 0.0) -> tuple[str, str]:
    """Three-way decision of eq. (decision) on an interval for Conf(c).

    Adoption claims that every requirement holds at once, so it needs the
    Frechet lower bound conf_lo >= 1 - delta. Rejection claims that a specific
    requirement fails, so it needs max_k P(h_k > b_k) >= 1 - delta' (with
    delta' = 0.5, some single requirement is more likely violated than not).
    Otherwise defer: a low joint confidence alone is not evidence of failure.
    """
    if conf_lo >= 1 - delta and not guards_ok:
        return "defer", "confidence met but a procedural guard G_i is not satisfied"
    if conf_lo >= 1 - delta and energy_cand >= energy_ref:
        return "defer", "confidence met but no energy gain over the reference"
    if conf_lo >= 1 - delta:
        return "adopt", f"Conf >= {conf_lo:.3f} >= {1 - delta:.2f}; guards hold; energy lower"
    if max_p_violation >= 1 - delta_prime:
        return "reject or modify", (f"max_k P(violation of requirement k) = {max_p_violation:.3f} "
                                    f">= 1 - delta' = {1 - delta_prime:.2f}")
    return "defer", (f"Conf in [{conf_lo:.3f}, {conf_hi:.3f}], "
                     f"max_k P(violation) = {max_p_violation:.3f}; keep reference, collect data")
