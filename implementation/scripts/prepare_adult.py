#!/usr/bin/env python3
"""Prepare the UCI Adult income data for the pilot (paper Sec. 07, pilot study).

Splits
    train    80% of adult.data (seeded), used to fit the reference model
    select   20% of adult.data, used to choose among candidates (L3)
    confirm  adult.test, the held-out confirmation set (L4), which also carries
             a mild distribution shift from the training file

Groups (protected attributes, not model inputs): sex x race (White / non-White).
Positive outcome Y=1: income > 50K. Features: five numeric (standardized with
training statistics) and five categorical (one-hot, categories fixed on train).

Output: implementation/data/cache/adult.npz (git-ignored; regenerate with this script).
Usage:  python3 -I scripts/prepare_adult.py
"""
import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.normpath(os.path.join(HERE, "..", "data", "cache"))
BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
        "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
        "hours-per-week", "native-country", "income"]
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "native-country"]
GROUP_NAMES = ["Female, non-White", "Female, White", "Male, non-White", "Male, White"]


def fetch(name: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + name, path)
    return path


def read_rows(path: str, skip_header: bool):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if skip_header and i == 0:
                continue
            line = line.strip().rstrip(".")
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != len(COLS) or "?" in parts:
                continue
            rows.append(dict(zip(COLS, parts)))
    return rows


def encode(rows, num_stats=None, cat_levels=None):
    if num_stats is None:
        num = np.array([[float(r[c]) for c in NUMERIC] for r in rows])
        num_stats = (num.mean(0), num.std(0) + 1e-9)
        cat_levels = {c: sorted({r[c] for r in rows}) for c in CATEGORICAL}
    num = np.array([[float(r[c]) for c in NUMERIC] for r in rows])
    num = (num - num_stats[0]) / num_stats[1]
    cats = []
    for c in CATEGORICAL:
        idx = {v: i for i, v in enumerate(cat_levels[c])}
        block = np.zeros((len(rows), len(cat_levels[c])), dtype=np.float32)
        for i, r in enumerate(rows):
            j = idx.get(r[c])
            if j is not None:  # unseen level in another split: all-zero block
                block[i, j] = 1.0
        cats.append(block)
    X = np.hstack([num.astype(np.float32)] + cats)
    names = [f"num:{c}" for c in NUMERIC]
    for c in CATEGORICAL:
        names += [f"cat:{c}={v}" for v in cat_levels[c]]
    y = np.array([1 if r["income"] == ">50K" else 0 for r in rows], dtype=np.uint8)
    g = np.array([2 * (r["sex"] == "Male") + (r["race"] == "White") for r in rows], dtype=np.int64)
    return X, y, g, num_stats, cat_levels, names


def main():
    rows_train_pool = read_rows(fetch("adult.data"), skip_header=False)
    rows_confirm = read_rows(fetch("adult.test"), skip_header=True)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows_train_pool))
    cut = int(0.8 * len(order))
    train_rows = [rows_train_pool[i] for i in order[:cut]]
    select_rows = [rows_train_pool[i] for i in order[cut:]]

    X_tr, y_tr, g_tr, stats, levels, names = encode(train_rows)
    X_se, y_se, g_se, _, _, _ = encode(select_rows, stats, levels)
    X_co, y_co, g_co, _, _, _ = encode(rows_confirm, stats, levels)
    out = os.path.join(CACHE, "adult.npz")
    np.savez_compressed(out, X_train=X_tr, y_train=y_tr, g_train=g_tr,
                        X_select=X_se, y_select=y_se, g_select=g_se,
                        X_confirm=X_co, y_confirm=y_co, g_confirm=g_co,
                        feature_names=np.array(names),
                        group_names=np.array(GROUP_NAMES))
    print(f"wrote {out}")
    for name, y, g in (("train", y_tr, g_tr), ("select", y_se, g_se), ("confirm", y_co, g_co)):
        counts = {GROUP_NAMES[k]: (int((g == k).sum()), int(((g == k) & (y == 1)).sum()))
                  for k in range(4)}
        print(f"{name:8s} n={len(y):6d} positives={int(y.sum()):5d}  (group: n, positives) {counts}")


if __name__ == "__main__":
    main()
