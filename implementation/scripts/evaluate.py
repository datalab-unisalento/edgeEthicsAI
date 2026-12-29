#!/usr/bin/env python3
"""Evaluate one device run: harms, flips, explanations, Conf and decision per candidate.

Usage:
    python3 -I scripts/evaluate.py --run results/<label> --split confirm
Writes results/<label>/decisions_<split>.json and prints a markdown table.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics.evaluate import EvalConfig, evaluate_run, to_markdown  # noqa: E402

DATA = os.path.join(ROOT, "data", "cache", "adult.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="confirm", choices=["select", "confirm"])
    ap.add_argument("--data", default=DATA, help="npz with group_names (adult or civilcomments)")
    ap.add_argument("--draws", type=int, default=100_000)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    group_names = [str(s) for s in np.load(args.data)["group_names"]]
    cfg = EvalConfig(draws=args.draws, boot=args.boot)
    report = evaluate_run(args.run, args.split, group_names, cfg)
    out = os.path.join(args.run, f"decisions_{args.split}.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"device={report['device']} split={args.split} -> {out}")
    print(to_markdown(report))


if __name__ == "__main__":
    main()
