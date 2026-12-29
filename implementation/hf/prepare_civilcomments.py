#!/usr/bin/env python3
"""Prepare the CivilComments (WILDS) text pilot: splits, groups and tokens.

Data: WILDS CivilComments (Koh et al. 2021), from the Civil Comments platform
with Jigsaw/Conversation AI toxicity ratings (Borkan et al. 2019), public
domain (CC0). Source on the Hugging Face Hub: pietrolesci/civilcomments-wilds,
which carries the WILDS processing and identity columns.

Label: the binary WILDS toxicity label (mean toxicity rating >= 0.5).
Groups: sex by race, mirroring the Adult pilot - female/male by black/White,
from the identity columns. These mark whether the comment *mentions* the
identity, not the author's identity; a known limitation of this data.

Splits (the model is not trained here, so no training split exists):
    select  the WILDS validation rows in the four groups (n=981): used as the
            int8 calibration data and as the selection split of the protocol
    confirm the WILDS test rows in the four groups (n=3,951): the held-out
            confirmation split, and a distribution shift for the reference,
            which was trained on Wikipedia comments (unitary/toxic-bert)

Tokens: the reference tokenizer (BERT uncased, vocab 30522), sequences padded
to 128. Written to hf/data/civilcomments.npz as int32 input_ids and uint8
attention_mask, plus y and g; git-ignored, regenerate with this script.

Usage:  python3 -I hf/prepare_civilcomments.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data")
GROUP_NAMES = ["Female, Black", "Female, White", "Male, Black", "Male, White"]
MAX_LEN = 128
CALIB_N = 512

import argparse  # noqa: E402


def group_arrays(male, female, black, white):
    """Group id 0..3 for rows that mention exactly one of male/female and one
    of black/White; -1 for every other row. Disjoint by construction: rows
    that mention both sexes, both races, or neither are not part of G."""
    one_sex = ((male == 1) & (female == 0)) | ((female == 1) & (male == 0))
    one_race = ((black == 1) & (white == 0)) | ((white == 1) & (black == 0))
    g = np.full(len(male), -1, dtype=np.int64)
    g[one_sex & one_race & (female == 1) & (black == 1)] = 0
    g[one_sex & one_race & (female == 1) & (white == 1)] = 1
    g[one_sex & one_race & (male == 1) & (black == 1)] = 2
    g[one_sex & one_race & (male == 1) & (white == 1)] = 3
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="pietrolesci/civilcomments-wilds")
    ap.add_argument("--tokenizer", default="unitary/toxic-bert")
    args = ap.parse_args()

    import torch  # noqa: F401  (datasets -> numpy only; torch for the tokenizer backend)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset(args.hub, "default")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def encode_split(split):
        d = ds[split]
        text = list(d["comment_text"])
        enc = tok(text, padding="max_length", truncation=True, max_length=MAX_LEN)
        ids = np.asarray(enc["input_ids"], dtype=np.int32)
        mask = np.asarray(enc["attention_mask"], dtype=np.uint8)
        male, female = np.asarray(d["male"]), np.asarray(d["female"])
        black, white = np.asarray(d["black"]), np.asarray(d["white"])
        y = np.asarray(d["toxicity"], dtype=np.uint8)
        g = group_arrays(male, female, black, white)
        keep = g >= 0
        return ids[keep], mask[keep], y[keep], g[keep]

    ids_se, mask_se, y_se, g_se = encode_split("validation")
    ids_co, mask_co, y_co, g_co = encode_split("test")

    # int8 calibration rows: random rows of the validation split that mention
    # an identity (calibration on the selection split, as in the Adult pilot)
    d = ds["validation"]
    idx_all = np.arange(len(d))
    rng = np.random.default_rng(0)
    with_id = idx_all[np.asarray(d["identity_any"]) == 1]
    calib_idx = rng.choice(with_id, size=min(CALIB_N, len(with_id)), replace=False)
    enc = tok([d[int(i)]["comment_text"] for i in calib_idx],
              padding="max_length", truncation=True, max_length=MAX_LEN)
    ids_cal = np.asarray(enc["input_ids"], dtype=np.int32)
    mask_cal = np.asarray(enc["attention_mask"], dtype=np.uint8)

    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, "civilcomments.npz")
    np.savez_compressed(out, ids_select=ids_se, mask_select=mask_se, y_select=y_se, g_select=g_se,
                        ids_confirm=ids_co, mask_confirm=mask_co, y_confirm=y_co, g_confirm=g_co,
                        ids_calib=ids_cal, mask_calib=mask_cal,
                        group_names=np.array(GROUP_NAMES))
    print(f"wrote {out}")
    for name, y, g in (("select", y_se, g_se), ("confirm", y_co, g_co)):
        counts = {GROUP_NAMES[k]: (int((g == k).sum()), int(((g == k) & (y == 1)).sum()))
                  for k in range(4)}
        print(f"{name:8s} n={len(y):6d} positives={int(y.sum()):5d}  (group: n, positives) {counts}")
    print(f"calib rows: {len(ids_cal)}")


if __name__ == "__main__":
    main()
