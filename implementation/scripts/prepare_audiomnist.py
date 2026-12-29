#!/usr/bin/env python3
"""Prepare the AudioMNIST data for the case study (paper Sec. 07, keyword spotting).

Task (binary keyword spotting): Y = 1 iff the utterance is the wake word ``zero'',
Y = 0 for every other spoken digit. This is the wake-word shape of KWS on an
MCU: one keyword against everything else.

Data: AudioMNIST, 30,000 recordings of the digits 0-9 by 60 speakers (50 each),
48 kHz 16-bit mono (https://github.com/soerenab/AudioMNIST). Speaker metadata
(age, sex, origin, accent) ships with the data.

Splits are by speaker, so no speaker appears in two splits, stratified by sex:
    train    7 female + 37 male speakers
    select   2 female + 3 male speakers
    confirm  3 female + 8 male speakers (11 speakers; the held-out set of L4)

Groups (protected attributes, not model inputs): speaker sex, as self-declared
in the metadata. Sex is stored as the group index g; accent is stored alongside
so that other groupings can be derived.

Features: log-mel spectrogram, 40 mel bins over 1 s at 16 kHz (25 ms window,
10 ms hop -> 98 frames), flattened for the MLP and standardized with training
statistics. The same pipeline is emitted at 8 kHz (25 ms window, 10 ms hop ->
78 frames) so that the sample-rate design choice of the anchor study can be
evaluated; the 48 kHz recordings are resampled to both rates.

Output: implementation/data/cache/audiomnist16.npz and audiomnist8.npz
(git-ignored; regenerate with this script).
Usage:  python3 -I scripts/prepare_audiomnist.py
"""
import io
import json
import os
import wave
import zipfile

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.normpath(os.path.join(HERE, "..", "data", "raw"))
CACHE = os.path.normpath(os.path.join(HERE, "..", "data", "cache"))
ZIP = os.path.join(RAW, "audio_mnist.zip")
TRAIN_SPK = SELECT_SPK = CONFIRM_SPK = None   # set in __main__, stratified by sex
META, NAMES, ROOT, DATA_ROOT = {}, [], "", ""


def stratified_split():
    """Speaker-disjoint split, stratified by sex: 7 F + 37 M train,
    2 F + 3 M select, 3 F + 8 M confirm (the held-out set of L4)."""
    female = sorted(int(k) for k, v in META.items() if v["gender"].lower() == "female")
    male = sorted(int(k) for k, v in META.items() if v["gender"].lower() == "male")
    assert len(female) == 12 and len(male) == 48, (len(female), len(male))
    train = set(female[:7]) | set(male[:37])
    select = set(female[7:9]) | set(male[37:40])
    confirm = set(female[9:]) | set(male[40:])
    return train, select, confirm


def read_wav(zf, name: str):
    with zf.open(name) as fh:
        raw = fh.read()
    with wave.open(io.BytesIO(raw)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, name
        frames = w.readframes(w.getnframes())
        sr = w.getframerate()
    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    g = np.gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def log_mel(x: np.ndarray, sr: int, n_mels: int = 40) -> np.ndarray:
    """Log-mel spectrogram of a 1 s clip, padded/truncated, flattened."""
    from scipy.fft import rfft

    win = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    n_fft = 1 << (win - 1).bit_length()
    frames = 1 + (len(x) - win) // hop if len(x) >= win else 0
    if frames < 1:                              # pad short clips with zeros
        x = np.pad(x, (0, win - len(x)))
        frames = 1
    idx = np.arange(win)[None, :] + hop * np.arange(frames)[:, None]
    frames_x = x[idx]
    spec = np.abs(rfft(frames_x * np.hanning(win), n=n_fft, axis=-1)) ** 2
    # mel filterbank on the grid up to sr/2
    f = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    melp = 2595.0 * np.log10(1.0 + f / 700.0)
    mel_pts = np.linspace(0.0, melp[-1], n_mels + 2)
    hz_pts = 700.0 * (10 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, f.size), dtype=np.float64)
    for m in range(n_mels):
        lo, ce, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (f - lo) / max(ce - lo, 1e-9)
        down = (hi - f) / max(hi - ce, 1e-9)
        fb[m] = np.clip(np.minimum(up, down), 0.0, 1.0) * (f >= lo) * (f <= hi)
    mel = spec @ fb.T
    return np.log(mel + 1e-6).T.astype(np.float32)   # (n_mels, frames)


def prepare(sr_target: int, frames_expected: int):
    out_path = os.path.join(CACHE, f"audiomnist{sr_target // 1000}.npz")
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping")
        return
    out = {}
    for split, spkrs in (("train", TRAIN_SPK), ("select", SELECT_SPK),
                         ("confirm", CONFIRM_SPK)):
        X, y, g, spk_ids, acc = [], [], [], [], []
        with zipfile.ZipFile(ZIP) as zf:
            for spk in sorted(spkrs):
                rec = META_INT[spk]
                sex = rec["gender"].lower()
                accent = rec["accent"]
                spk_dir = f"{ROOT}{spk:02d}/"
                clip_names = sorted(n for n in NAMES
                                    if n.startswith(spk_dir) and n.endswith(".wav"))
                for name in clip_names:
                    digit = int(os.path.basename(name).split("_")[0])  # <digit>_<spk>_<rep>.wav
                    x, sr = read_wav(zf, name)
                    x = resample(x, sr, sr_target)[:sr_target]   # 1 s
                    if len(x) < sr_target:
                        x = np.pad(x, (0, sr_target - len(x)))
                    X.append(log_mel(x, sr_target).ravel())
                    y.append(int(digit == 0))
                    g.append(int(sex == "male"))
                    spk_ids.append(spk)
                    acc.append(accent)
        X = np.stack(X).astype(np.float32)
        # standardize with training statistics only on the train split
        if split == "train":
            global STATS
            STATS = (X.mean(0), X.std(0) + 1e-6)
        X = (X - STATS[0]) / STATS[1]
        out[f"X_{split}"] = X
        out[f"y_{split}"] = np.array(y, dtype=np.uint8)
        out[f"g_{split}"] = np.array(g, dtype=np.int64)
        out[f"speaker_{split}"] = np.array(spk_ids, dtype=np.int64)
        out[f"accent_{split}"] = np.array(acc)
    out["group_names"] = np.array(["Female", "Male"])
    out["feature_names"] = np.array([f"mel{m}f{t}" for m in range(40)
                                     for t in range(frames_expected)])   # matches the C-order flatten
    np.savez_compressed(out_path, **out)
    for split in ("train", "select", "confirm"):
        yv, gv = out[f"y_{split}"], out[f"g_{split}"]
        sizes = {name: int((gv == k).sum()) for k, name in enumerate(["F", "M"])}
        pos = {name: int((yv[gv == k] == 1).sum()) for k, name in enumerate(["F", "M"])}
        print(f"sr={sr_target} {split:8s} n={len(yv):6d} pos={int(yv.sum()):5d} "
              f"groups n={sizes} positives={pos}")


if __name__ == "__main__":
    with zipfile.ZipFile(ZIP) as z:
        NAMES = z.namelist()
        META_NAME = next(n for n in NAMES if n.endswith("audioMNIST_meta.txt"))
        ROOT = META_NAME[:-len("audioMNIST_meta.txt")]   # .../AudioMNIST-master/data/
        with z.open(META_NAME) as fh:
            META.update(json.loads(fh.read().decode()))
    print(f"speakers in metadata: {len(META)}")
    META_INT = {int(k): v for k, v in META.items()}
    TRAIN_SPK, SELECT_SPK, CONFIRM_SPK = stratified_split()
    print(f"train {len(TRAIN_SPK)} speakers, select {len(SELECT_SPK)}, "
          f"confirm {len(CONFIRM_SPK)}")
    STATS = None
    prepare(16000, 98)
    STATS = None
    prepare(8000, 78)
