#!/usr/bin/env python3
"""Facet counts from the coded workbook (paper Sec. 04, RQ1/RQ3).

Usage:  python3 analysis/scripts/facet_counts.py
Prints, from analysis/coded/core-823-coded.csv:
  - ethical-dimension totals with the role breakdown (multi-label: a paper
    coded on two dimensions counts in both),
  - technique totals with the role breakdown,
  - model-family (modality) totals.
Numbers quoted in the paper come from this script.
"""
import collections
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.normpath(os.path.join(HERE, "..", "coded", "core-823-coded.csv"))
ROLES = ["R1", "R2", "R3", "R4", "R5", "R6"]


def split(v):
    return [s.strip() for s in (v or "").split(";") if s.strip()]


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    dims = collections.Counter()
    dimrole = collections.defaultdict(collections.Counter)
    tech = collections.Counter()
    techrole = collections.defaultdict(collections.Counter)
    mod = collections.Counter()
    for r in rows:
        for d in split(r["dimension"]):
            dims[d] += 1
            dimrole[d][r["role"]] += 1
        for t in split(r["technique"]):
            tech[t] += 1
            techrole[t][r["role"]] += 1
        for m in split(r["modality"]):
            mod[m] += 1
    print("--- dimension totals (multi-label) ---")
    for d, c in dims.most_common():
        rb = " ".join(f"{k}={dimrole[d][k]}" for k in ROLES)
        print(f"{d}: {c}  {rb}")
    print("--- techniques ---")
    for t, c in tech.most_common():
        rb = " ".join(f"{k}={techrole[t][k]}" for k in ROLES)
        print(f"{t}: {c}  {rb}")
    print("--- modality ---")
    for m, c in mod.most_common():
        print(f"{m}: {c}")


if __name__ == "__main__":
    main()
