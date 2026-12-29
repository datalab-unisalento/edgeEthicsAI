#!/usr/bin/env python3
"""Bubble plots of the coded core set: dimension x role and dimension x deployment.

Input : analysis/coded/core-823-coded.csv   (the coded workbook, one row per core paper)
        Columns: id, dimension, role, deployment
        - dimension and deployment may hold several labels separated by ';'
        - role holds one label (R1..R6)
        - dimension labels: see DIMENSIONS below; deployment: see DEPLOYMENTS below
Output: paper/generated/fig-bubble-dim-role.tex and fig-bubble-dim-deploy.tex
        (TikZ fragments, input into the paper; no images)
        paper/generated/bubble-counts.tex  (count and expected-count tables)

Rule (paper Sec. 4): observed counts are drawn as bubble AREA. A cell is marked when its
observed count is below half of its expected count, where the expected count assumes that
the two facets are independent: E_ij = N * p_i * q_j, with p_i and q_j the shares of each
label (multi-label facets are counted per label, so the expected counts are approximate).

Usage: python3 -I analysis/scripts/bubble_plots.py [--input path] [--check]
  --check  only verify the input file and print the cross-tabs
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
DEFAULT_INPUT = os.path.join(ROOT, "analysis", "coded", "core-823-coded.csv")

GEN_DIR = os.path.join(ROOT, "paper", "generated")

DIMENSIONS = ["Fairness & bias", "Privacy & data protection", "Security & robustness",
              "Safety & harmful content", "Transparency & explainability",
              "Trustworthiness & governance", "Environmental sustainability",
              "Social impact & inclusion"]
DEPLOY_SHORT = ["MCU /\\\\TinyML", "Mobile \\&\\\\wearable", "Edge / IoT\\\\embedded",
                "Cloud /\\\\server", "Not\\\\specified"]
ROLES = ["R1", "R2", "R3", "R4", "R5", "R6"]
DEPLOYMENTS = ["Microcontrollers / TinyML", "Mobile & wearable", "Edge / IoT / embedded",
               "Cloud / server", "Not specified"]


def load(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            dims = [d.strip() for d in r["dimension"].split(";") if d.strip()]
            deps = [d.strip() for d in r["deployment"].split(";") if d.strip()]
            role = r["role"].strip()
            for d in dims:
                if d not in DIMENSIONS:
                    raise ValueError(f"{r['id']}: unknown dimension {d!r}")
            for d in deps:
                if d not in DEPLOYMENTS:
                    raise ValueError(f"{r['id']}: unknown deployment {d!r}")
            if role not in ROLES:
                raise ValueError(f"{r['id']}: unknown role {role!r}")
            rows.append({"id": r["id"], "dims": dims, "deps": deps, "role": role})
    return rows


def crosstab(rows, col_key, cols):
    """Observed counts per (dimension, column label) and the independence baseline."""
    n = len(rows)
    obs = {(d, c): 0 for d in DIMENSIONS for c in cols}
    dim_n = {d: 0 for d in DIMENSIONS}
    col_n = {c: 0 for c in cols}
    for r in rows:
        labels = r[col_key] if isinstance(r[col_key], list) else [r[col_key]]
        for d in set(r["dims"]):
            dim_n[d] += 1
        for c in set(labels):
            col_n[c] += 1
        for d in set(r["dims"]):
            for c in set(labels):
                obs[(d, c)] += 1
    exp = {(d, c): n * (dim_n[d] / n) * (col_n[c] / n) if n else 0.0 for d in DIMENSIONS for c in cols}
    return obs, exp


def below_half(obs, exp):
    return {k: (exp[k] > 0 and obs[k] < 0.5 * exp[k]) for k in obs}


def bubble_tikz(title, obs, exp, cols, col_titles):
    """TikZ fragment (a tikzpicture environment) for \\input into the paper."""
    flagged = below_half(obs, exp)
    vmax = max(obs.values()) or 1
    rmax = 0.42
    lines = [
        r"\begin{tikzpicture}[x=1.75cm,y=0.95cm, font=\small]",
    ]
    for j, c in enumerate(cols):
        lines.append(rf"  \node[font=\scriptsize, align=center, text width=2.1cm] at ({j},{len(DIMENSIONS)}.55) {{{col_titles[j]}}};")
    for i, d in enumerate(DIMENSIONS):
        y = len(DIMENSIONS) - 1 - i
        lines.append(rf"  \node[anchor=east] at (-0.6,{y}) {{{d.replace('&', r'\&')}}};")
        for j, c in enumerate(cols):
            k = (d, c)
            o = obs[k]
            if o > 0:
                rad = max(0.22, rmax * math.sqrt(o / vmax))  # floor keeps the count legible
                color = "red!70!black" if flagged[k] else "teal!70!black"
                fill = "red!15" if flagged[k] else "teal!15"
                lines.append(rf"  \filldraw[draw={color}, fill={fill}, line width=0.6pt] ({j},{y}) circle ({rad:.3f}cm);")
                lines.append(rf"  \node[font=\scriptsize] at ({j},{y}) {{{o}}};")
            else:
                lines.append(rf"  \node[font=\scriptsize, gray] at ({j},{y}) {{0}};")
    lines += [r"\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def tables(obs, exp, cols):
    out = []
    for d in DIMENSIONS:
        out.append(d + ": " + "  ".join(f"{c}={obs[(d, c)]}/{exp[(d, c)]:.1f}" for c in cols))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.input):
        sys.exit(f"coded workbook not found: {args.input}\n"
                 "Export it as CSV (columns: id, dimension, role, deployment) to produce the bubble plots.")
    rows = load(args.input)
    o1, e1 = crosstab(rows, "role", ROLES)
    o2, e2 = crosstab(rows, "deps", DEPLOYMENTS)
    if args.check:
        print(f"{len(rows)} papers")
        print(tables(o1, e1, ROLES))
        print(tables(o2, e2, DEPLOYMENTS))
        return
    os.makedirs(GEN_DIR, exist_ok=True)
    with open(os.path.join(GEN_DIR, "fig-bubble-dim-role.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by analysis/scripts/bubble_plots.py -- do not edit\n")
        fh.write(bubble_tikz("role", o1, e1, ROLES, ROLES))
    with open(os.path.join(GEN_DIR, "fig-bubble-dim-deploy.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by analysis/scripts/bubble_plots.py -- do not edit\n")
        fh.write(bubble_tikz("deploy", o2, e2, DEPLOYMENTS, DEPLOY_SHORT))
    with open(os.path.join(GEN_DIR, "bubble-counts.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by analysis/scripts/bubble_plots.py\n")
        fh.write(r"\begin{verbatim}" + "\n" + tables(o1, e1, ROLES) + "\n\n" + tables(o2, e2, DEPLOYMENTS) + "\n" + r"\end{verbatim}" + "\n")
    print(f"wrote bubble TikZ fragments for {len(rows)} papers to paper/generated/")


if __name__ == "__main__":
    main()
