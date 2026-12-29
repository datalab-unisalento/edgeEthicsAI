#!/usr/bin/env python3
"""Compute Cohen's kappa for the second-coder sample (analysis/kits/kappa-sample).

Usage:
    python3 verify-kappa.py --coded sample-papers-coded.csv [--first first-coder-key.csv]

Reads the returned sample (with `role_2` and `dimension_2` columns filled by the
second coder), joins it with the first coder's key on EID, and reports:
  - Cohen's kappa over the role codes (R1-R6, one per paper);
  - Cohen's kappa per ethical dimension (present/absent), against the
    rule-assigned codes (a check of the keyword rules, not of a second human);
  - raw agreement percentages.

Kappa is undefined when a code appears for only one coder; those cases are
reported separately.
"""
import argparse
import csv
import math
import os
import sys

DIMS = ["Fairness & bias", "Privacy & data protection", "Security & robustness",
        "Safety & harmful content", "Transparency & explainability",
        "Trustworthiness, accountability & governance",
        "Environmental sustainability", "Social impact, access & inclusion"]


def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        return {r["EID"]: r for r in csv.DictReader(fh)}


def read_xlsx(path):
    """Read the returned second-coding workbook: role from the role_2 column,
    dimensions from the eight yes/no columns."""
    from openpyxl import load_workbook

    ws = load_workbook(path, read_only=True)["Code"]
    rows = list(ws.iter_rows(values_only=True))
    head = list(rows[0])
    i_role = head.index("role_2 (dropdown)")
    dim_cols = [(head.index(h), h[:-len(" (yes/no)")]) for h in head
                if isinstance(h, str) and h.endswith(" (yes/no)")]
    out = {}
    for r in rows[1:]:
        if r[1] is None:
            continue
        rec = {"role_2": (r[i_role] or "").strip(),
               "dimension_2": "; ".join(name for idx, name in dim_cols
                                        if str(r[idx]).strip().lower() == "yes")}
        out[str(r[1])] = rec
    return out


def kappa(labels1, labels2):
    """Cohen's kappa for two aligned label lists; None when undefined
    (fewer than two categories on either side, or no chance agreement left)."""
    assert len(labels1) == len(labels2)
    n = len(labels1)
    cats1, cats2 = set(labels1), set(labels2)
    if len(cats1) < 2 or len(cats2) < 2:
        return None, n
    cats = sorted(cats1 | cats2)
    po = sum(a == b for a, b in zip(labels1, labels2)) / n
    pe = sum(labels1.count(c) * labels2.count(c) for c in cats) / n ** 2
    if pe == 1.0:
        return None, n
    return (po - pe) / (1.0 - pe), n


def parse_dims(cell):
    cell = (cell or "").strip()
    if not cell:
        return set()
    return {d.strip().lower() for d in cell.replace(";", ";").split(";")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coded", required=True, nargs="+",
                    help="the returned sample(s), filled in — one or more CSVs "
                         "or returned .xlsx workbooks (both parts)")
    ap.add_argument("--first", default=os.path.join(os.path.dirname(__file__),
                                                    "first-coder-key.csv"))
    args = ap.parse_args()
    first = read_csv(args.first)
    coded = {}
    for path in args.coded:
        part = read_xlsx(path) if path.endswith(".xlsx") else read_csv(path)
        overlap = set(part) & set(coded)
        if overlap:
            print(f"warning: {len(overlap)} duplicate EIDs across files")
        coded.update(part)
    common = [e for e in coded if e in first]
    missing = [e for e in coded if e not in first]
    if missing:
        print(f"warning: {len(missing)} EIDs not in the first-coder key")

    # role kappa
    r1 = [first[e]["role"].strip() for e in common]
    r2 = [coded[e]["role_2"].strip() for e in common]
    k, n = kappa(r1, r2)
    agree = sum(a == b for a, b in zip(r1, r2))
    print(f"role (n={n}): Cohen's kappa = "
          + (f"{k:.3f}" if k is not None else "undefined (a coder used a single code)")
          + f", raw agreement {agree}/{n} = {agree / max(1, n):.1%}")

    # per-dimension kappa (second coder vs the rule-assigned codes)
    print("\ndimension (present/absent): kappa vs the keyword rules")
    for d in DIMS:
        a = [int(float(first[e][f"dim:{d}"])) for e in common]
        b = [int(d.lower() in parse_dims(coded[e]["dimension_2"])) for e in common]
        k, n = kappa(a, b)
        agree = sum(x == y for x, y in zip(a, b))
        print(f"  {d:52s} kappa = "
              + (f"{k:+.3f}" if k is not None else "  n/a  (constant code)")
              + f", agreement {agree}/{n} = {agree / max(1, n):.1%}")
    print("\ndimension (second coder vs first coder): n/a — the first coder's "
          "dimensions are the rule-assigned ones; if you want a human-human "
          "dimension kappa, have the first coder recode the sample by hand.")


if __name__ == "__main__":
    main()
