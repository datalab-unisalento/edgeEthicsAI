#!/usr/bin/env python3
"""Illustrative computation of Conf(c) for the worked example in the paper.

Hypothetical paired evaluation of a reference model and a compressed model
on the positives (Y = 1) of one small group.  Each example falls in one of
four cells: both correct, only the reference correct (n10), only the
compressed model correct (n01), both wrong.  With a Dirichlet posterior over
the four cell probabilities, the added false-negative rate is
Delta = p10 - p01, and Conf = P(Delta <= eps | data) is estimated by Monte
Carlo.  The same observed Delta (1 percentage point) is evaluated at two
sample sizes to show that equal point estimates can carry unequal evidence.

Usage:  python3 -I analysis/scripts/toy_confidence.py
"""
import random

EPS = 0.02          # tolerated added FNR (2 percentage points)
DRAWS = 200_000
PRIOR = 0.5         # Jeffreys-type Dirichlet prior on each cell


def conf(n11, n10, n01, n00, eps=EPS, draws=DRAWS, seed=1):
    rng = random.Random(seed)
    ok = 0
    for _ in range(draws):
        g = [rng.gammavariate(n + PRIOR, 1.0) for n in (n11, n10, n01, n00)]
        s = sum(g)
        if (g[1] - g[2]) / s <= eps:
            ok += 1
    return ok / draws


if __name__ == "__main__":
    for scale in (1, 10):
        cells = [174 * scale, 6 * scale, 4 * scale, 16 * scale]
        n = sum(cells)
        d_hat = (cells[1] - cells[2]) / n
        print(f"n = {n:5d} positives  observed Delta = {d_hat:.3f}  "
              f"Conf = P(Delta <= {EPS}) = {conf(*cells):.3f}")
