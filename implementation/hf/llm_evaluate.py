#!/usr/bin/env python3
"""Evaluate the small-LLM toxicity runs with the framework's fairness block.

The LLM runs have no explanation requirements (no declared explanation
facility; the paper states this), so the evidential assessment uses the
fairness block alone: Conf_F from the paired Dirichlet posterior, adoption
needing Conf_F >= 1 - delta, rejection a single fairness requirement violated
with probability >= 1 - delta', and the resource condition on the measured
latency. Writes decisions_confirm.json / decisions_select.json with the same
schema as evaluate.py.

Usage:  python3 -I hf/llm_evaluate.py --label nuc
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics.confidence import decide, fairness_confidence  # noqa: E402
from edgeethics.metrics import disparity, flip_rate, group_harms, group_sizes, paired_cells  # noqa: E402

DATA = os.path.join(HERE, "data", "civilcomments.npz")


def _f(x):
    x = float(x)
    return None if np.isnan(x) else x


def evaluate_run(run_dir, split, group_names, cfg):
    z = dict(np.load(os.path.join(run_dir, f"civilcomments.npz")))
    y, g = z[f"y_{split}"], z[f"g_{split}"]
    G = len(group_names)
    ref_pred = z[f"pred_ref_{split}"]
    rows = []
    for name in z:
        if not name.startswith("pred_") or not name.endswith(f"_{split}"):
            continue
        cand = name[len("pred_"):-len(f"_{split}")]
        if cand == "ref":
            continue
        cand_pred = z[name]
        cells = paired_cells(y, ref_pred, cand_pred, g, G)
        H_ref, H_cand = group_harms(cells, cfg["w_fn"], cfg["w_fp"])
        delta_h = H_cand - H_ref
        conf_f = fairness_confidence(cells, cfg["eps_f"], cfg["eta"], cfg["w_fn"],
                                     cfg["w_fp"], cfg["delta"], cfg["draws"],
                                     prior=0.5, seed=cfg["seed"])
        sizes = group_sizes(y, g, G)
        small = [group_names[k] for k in range(G) if sizes[k, 1] < cfg["min_positives"]
                 or sizes[k, 0] < cfg["min_positives"]]
        # single-block evidence: the Frechet bounds of one block are the block
        action, reason = decide(conf_f.conf, conf_f.conf, cfg["delta"], cfg["delta_prime"],
                                True, 1.0, 1.0, conf_f.max_p_violation)
        if small:
            reason += f"; groups too small to decide: {', '.join(small)}"
        rows.append({
            "candidate": cand,
            "accuracy": float(np.mean(cand_pred == y)),
            "accuracy_ref": float(np.mean(ref_pred == y)),
            "delta_harm": dict(zip(group_names, map(_f, delta_h))),
            "delta_harm_worst": _f(np.nanmax(delta_h)),
            "disparity_ref": _f(disparity(H_ref)),
            "disparity_cand": _f(disparity(H_cand)),
            "flip_rate": dict(zip(group_names, map(_f, flip_rate(ref_pred, cand_pred, g, G)))),
            "conf_fairness": conf_f.conf,
            "conf_lower_bound": conf_f.conf,
            "conf_upper_bound": conf_f.conf,
            "max_p_violation": conf_f.max_p_violation,
            "n_positives": {group_names[k]: int(sizes[k, 1]) for k in range(G)},
            "small_groups": small,
            "action": action,
            "reason": reason,
            "explanation_requirements": "not instantiated for LLM runs",
        })
    return {"device": run_dir, "split": split, "config": cfg, "candidates": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="nuc")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--eps-f", type=float, default=0.02)
    ap.add_argument("--eta", type=float, default=0.02)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--delta-prime", type=float, default=0.5)
    ap.add_argument("--draws", type=int, default=100_000)
    args = ap.parse_args()

    group_names = [str(s) for s in np.load(args.data)["group_names"]]
    cfg = {"eps_f": args.eps_f, "eta": args.eta, "delta": args.delta,
           "delta_prime": args.delta_prime, "w_fn": 1.0, "w_fp": 1.0,
           "draws": args.draws, "seed": 1, "min_positives": 30}
    for key in ("smollm2", "qwen05", "tinyllama"):
        run_dir = os.path.join(ROOT, "results", f"llm-{key}-{args.label}")
        if not os.path.isdir(run_dir):
            print(f"skip {run_dir} (missing)")
            continue
        with open(os.path.join(run_dir, "host.json")) as fh:
            host = json.load(fh)
        cfg_full = {**cfg, "model": host["model"]}
        for split in ("confirm", "select"):
            rep = evaluate_run(run_dir, split, group_names, cfg_full)
            with open(os.path.join(run_dir, f"decisions_{split}.json"), "w") as fh:
                json.dump(rep, fh, indent=2)
            if split == "confirm":
                print(f"== {key} ({host['model']})")
                for r in rep["candidates"]:
                    print(f"  {r['candidate']:8s} acc {r['accuracy']:.3f} "
                          f"worst dF {100 * r['delta_harm_worst']:+.1f} pp "
                          f"ConfF {r['conf_fairness']:.2f} maxPviol {r['max_p_violation']:.2f} "
                          f"-> {r['action']}")


if __name__ == "__main__":
    main()
