"""Paired evaluation of all candidates from the per-device run outputs (paper Sec. 06-07).

For each candidate c, against the reference m_ref run on the same device:
    harm vector    Delta^F_g(c) per group (never summed), with a Dirichlet Conf
    disparity      Disp(m_c) <= Disp(m_ref) + eta
    flips          Phi_g(c), per group
    agreement      1 - Agr_g(c) <= eps_agr, per group
    faithfulness   Delta^{X,mu}_g(c) <= eps_x for mu in {top-1, top-3}, per group
    Conf           Frechet lower bound  P(F and X) >= P(F) + P(X) - 1, where
                   P(F) is the Dirichlet posterior over the fairness requirements and
                   P(X) a nonparametric bootstrap over examples for the explanation ones.
                   Adoption uses the lower bound; rejection uses the largest marginal
                   probability that a single requirement is violated.
    decision       three-way rule of eq. (decision); guards G_i are procedural only
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from .confidence import decide, fairness_confidence
from .metrics import disparity, flip_rate, group_harms, group_sizes, paired_cells


@dataclass
class EvalConfig:
    eps_f: float = 0.02        # tolerated added group harm (2 pp)
    eta: float = 0.02          # tolerated increase in disparity (2 pp)
    eps_agr: float = 0.10      # tolerated loss of explanation agreement, 1 - Agr_g
    eps_x: float = 0.05        # tolerated loss of faithfulness (5 pp)
    delta: float = 0.05        # residual doubt tolerated for adoption
    delta_prime: float = 0.50  # evidence threshold for rejection
    w_fn: float = 1.0
    w_fp: float = 1.0
    draws: int = 100_000       # Dirichlet draws
    boot: int = 2000           # bootstrap resamples for explanation requirements
    min_positives: int = 30    # groups below this are reported as too small to decide
    seed: int = 1


def load_run(run_dir: str, split: str):
    z = dict(np.load(os.path.join(run_dir, f"{split}.npz")))
    with open(os.path.join(run_dir, "host.json")) as fh:
        host = json.load(fh)
    with open(os.path.join(run_dir, "timing.json")) as fh:
        timing = json.load(fh)
    names = [k[len("pred_"):] for k in z if k.startswith("pred_") and k != "pred_ref"]
    return z, host, timing, names


def _agreement(rho_raw: np.ndarray) -> np.ndarray:
    """Map a Spearman rank correlation rho_S in [-1, 1] onto the agreement
    scale Agr in [0, 1] (Sec. 06): Agr = (rho_S + 1) / 2."""
    return (np.asarray(rho_raw, dtype=float) + 1.0) / 2.0


def _group_means(values: np.ndarray, g: np.ndarray, G: int, idx=None):
    """Per-group means, ignoring NaN entries (explanations are computed on a
    subsample for the language-model pilot; NaN otherwise)."""
    if idx is not None:
        values, g = values[idx], g[idx]
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    sums = np.bincount(np.asarray(g)[ok], weights=v[ok], minlength=G)
    cnt = np.bincount(np.asarray(g)[ok], minlength=G).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, sums / cnt, np.nan)


def _explanation_confidence(z, name, G, cfg: EvalConfig, rng):
    """Bootstrap P(all explanation requirements hold) and the largest marginal
    probability that a single explanation requirement is violated."""
    g = z["g"]
    rho = _agreement(z[f"rho_{name}"])
    f = {m: (z[f"faith{m}_{name}"], z[f"faith{m}_ref"]) for m in (1, 3)}
    valid = np.where(~np.isnan(rho))[0]      # resample within the explanation subsample
    ok = np.zeros(cfg.boot, dtype=bool)
    # Requirements: agreement per group, faithfulness loss per group and metric
    # requirement k in {1, 3}; track each marginal failure across bootstrap draws.
    n_reqs = G * (1 + len(f))
    fails = np.zeros((cfg.boot, n_reqs), dtype=bool)
    for b in range(cfg.boot):
        idx = valid[rng.integers(0, len(valid), len(valid))]
        agr = _group_means(rho, g, G, idx)
        fails[b, :G] = (1.0 - agr) > cfg.eps_agr
        pos = G
        for m, (fc, fr) in f.items():
            hc = 1.0 - _group_means(fc, g, G, idx)
            hr = 1.0 - _group_means(fr, g, G, idx)
            fails[b, pos:pos + G] = (hc - hr) > cfg.eps_x
            pos += G
        ok[b] = not fails[b].any()
    return float(ok.mean()), float(fails.mean(axis=0).max())


def evaluate_candidate(z, name: str, group_names, host, timing, cfg: EvalConfig, rng):
    y, g = z["y"], z["g"]
    G = len(group_names)
    ref_pred, cand_pred = z["pred_ref"], z[f"pred_{name}"]
    cells = paired_cells(y, ref_pred, cand_pred, g, G)
    H_ref, H_cand = group_harms(cells, cfg.w_fn, cfg.w_fp)
    delta_h = H_cand - H_ref
    disp_ref, disp_cand = disparity(H_ref), disparity(H_cand)

    flips = flip_rate(ref_pred, cand_pred, g, G)
    agr = _group_means(_agreement(z[f"rho_{name}"]), g, G)
    hx = {}
    for m in (1, 3):
        hx_ref = 1.0 - _group_means(z[f"faith{m}_ref"], g, G)
        hx_c = 1.0 - _group_means(z[f"faith{m}_{name}"], g, G)
        hx[m] = (hx_ref, hx_c, hx_c - hx_ref)

    conf_f = fairness_confidence(cells, cfg.eps_f, cfg.eta, cfg.w_fn, cfg.w_fp,
                                 cfg.delta, cfg.draws, prior=0.5, seed=cfg.seed)
    conf_x, p_x_viol = _explanation_confidence(z, name, G, cfg, rng)
    conf_lower = max(0.0, conf_f.conf + conf_x - 1.0)   # Frechet lower bound on P(F and X)
    conf_upper = min(conf_f.conf, conf_x)               # Frechet upper bound
    p_viol_max = max(conf_f.max_p_violation, p_x_viol)  # largest single-requirement violation

    sizes = group_sizes(y, g, G)
    small = [group_names[k] for k in range(G) if sizes[k, 1] < cfg.min_positives
             or sizes[k, 0] < cfg.min_positives]

    use_energy = timing[name].get("energy_j_per_inference") is not None and \
        timing["ref"].get("energy_j_per_inference") is not None
    if use_energy:
        e_c, e_ref, e_name = timing[name]["energy_j_per_inference"], \
            timing["ref"]["energy_j_per_inference"], "energy_J_per_inference"
    else:
        e_c, e_ref, e_name = timing[name]["latency_ms_median"], \
            timing["ref"]["latency_ms_median"], "latency_ms (energy not metered)"
    action, reason = decide(conf_lower, conf_upper, cfg.delta, cfg.delta_prime, True, e_c, e_ref,
                            p_viol_max)
    if small:
        reason += f"; groups too small to decide: {', '.join(small)}"

    return {
        "candidate": name,
        "device": host["label"],
        "accuracy": float(np.mean(cand_pred == y)),
        "accuracy_ref": float(np.mean(ref_pred == y)),
        "harm_ref": dict(zip(group_names, map(_f, H_ref))),
        "harm_cand": dict(zip(group_names, map(_f, H_cand))),
        "delta_harm": dict(zip(group_names, map(_f, delta_h))),
        "delta_harm_worst": _f(np.nanmax(delta_h)),
        "disparity_ref": _f(disp_ref),
        "disparity_cand": _f(disp_cand),
        "flip_rate": dict(zip(group_names, map(_f, flips))),
        "agreement": dict(zip(group_names, map(_f, agr))),
        "faith_harm_delta_top1_worst": _f(np.nanmax(hx[1][2])),
        "faith_harm_delta_top3_worst": _f(np.nanmax(hx[3][2])),
        "conf_fairness": conf_f.conf,
        "conf_fairness_parts": {"nonpej": conf_f.p_nonpej, "disparity": conf_f.p_disp},
        "per_group_p_delta_le_eps": {group_names[k]: v for k, v in conf_f.per_group_p_leq_eps.items()},
        "freq_upper_bound_delta_fnr": {group_names[k]: _f(v) for k, v in conf_f.freq_upper.items()},
        "conf_explanations": conf_x,
        "conf_lower_bound": conf_lower,
        "conf_upper_bound": conf_upper,
        "max_p_violation": p_viol_max,
        "n_positives": {group_names[k]: int(sizes[k, 1]) for k in range(G)},
        "n_negatives": {group_names[k]: int(sizes[k, 0]) for k in range(G)},
        "small_groups": small,
        "energy_metric": e_name,
        "e_candidate": _f(e_c),
        "e_reference": _f(e_ref),
        "action": action,
        "reason": reason,
    }


def _f(x):
    x = float(x)
    return None if np.isnan(x) else x


def evaluate_run(run_dir: str, split: str, group_names, cfg: EvalConfig | None = None):
    cfg = cfg or EvalConfig()
    z, host, timing, names = load_run(run_dir, split)
    rng = np.random.default_rng(cfg.seed)
    rows = [evaluate_candidate(z, n, group_names, host, timing, cfg, rng) for n in names]
    return {"device": host["label"], "split": split, "config": asdict(cfg), "candidates": rows}


def to_markdown(report: dict) -> str:
    lines = [
        f"| Candidate | Acc | Worst Delta^F (pp) | Disp ref -> cand (pp) | Max flip Phi (%) "
        f"| Min Agr | Worst Delta^X top-3 (pp) | Conf F | Conf X | Conf interval | Decision |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["candidates"]:
        if r["candidate"] == "ref":
            continue
        fl = [v for v in r["flip_rate"].values() if v is not None]
        ag = [v for v in r["agreement"].values() if v is not None]
        lines.append(
            f"| {r['candidate']} | {r['accuracy']:.3f} | {100 * r['delta_harm_worst']:+.1f} "
            f"| {100 * r['disparity_ref']:.1f} -> {100 * r['disparity_cand']:.1f} "
            f"| {100 * max(fl):.1f} | {min(ag):.3f} | {100 * r['faith_harm_delta_top3_worst']:+.1f} "
            f"| {r['conf_fairness']:.3f} | {r['conf_explanations']:.3f} | [{r['conf_lower_bound']:.3f}, {r['conf_upper_bound']:.3f}] "
            f"| {r['action']} |")
    return "\n".join(lines)
