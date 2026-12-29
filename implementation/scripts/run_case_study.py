#!/usr/bin/env python3
"""Run the keyword-spotting case study end to end on this machine (paper Sec. 07).

Steps, in order (each can be skipped with --skip):
    prepare    resample AudioMNIST and write the two caches (16 kHz and 8 kHz)
    build      train the reference and candidates for both rates
    device     run the numpy reference and candidates on this host (P1/P2)
    onnx       export float and QDQ-int8 ONNX graphs for both rates
    ort        run the ONNX Runtime pass on this host
    evaluate   paired evaluation, Conf and decision for every candidate
    diag       run-level diagnostics for both rates
    tables     dataset and decision tables for the paper

Usage:  python3 -I scripts/run_case_study.py --device-label nuc
Runs are labelled <am16|am8>-<device-label>; the ORT runs add -ort.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

CACHE = os.path.join(ROOT, "data", "cache")
RESULTS = os.path.join(ROOT, "results")
RATES = {"16": os.path.join(CACHE, "audiomnist16.npz"),
         "8": os.path.join(CACHE, "audiomnist8.npz")}


def run(cmd):
    print("+", " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)),
          flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device-label", default="nuc",
                    help="short label of this host, used in run directory names")
    ap.add_argument("--skip", nargs="*", default=[], choices=[
        "prepare", "build", "device", "onnx", "ort", "evaluate", "diag", "tables"])
    args = ap.parse_args()
    skip = set(args.skip)

    if "prepare" not in skip:
        run([sys.executable, "-I", os.path.join(HERE, "prepare_audiomnist.py")])

    models = {}
    for rate, npz in RATES.items():
        models[rate] = os.path.join(ROOT, f"models-am{rate}")
        if "build" not in skip:
            run([sys.executable, "-I", os.path.join(HERE, "build_candidates.py"),
                 "--data", npz, "--out", models[rate]])
    if "build" in skip:
        for rate, npz in RATES.items():
            models[rate] = os.path.join(ROOT, f"models-am{rate}")

    for rate, npz in RATES.items():
        label = f"am{rate}-{args.device_label}"
        out = os.path.join(RESULTS, label)
        if "device" not in skip:
            run([sys.executable, "-I", os.path.join(HERE, "run_device.py"),
                 "--label", label, "--task", "audiomnist",
                 "--models", models[rate], "--data", npz, "--out", out,
                 "--record-hostname"])
        onnx_dir = os.path.join(models[rate], "onnx")
        if "onnx" not in skip:
            run([sys.executable, "-I", os.path.join(HERE, "export_onnx.py"),
                 "--models", models[rate], "--onnx", onnx_dir, "--data", npz])
        if "ort" not in skip:
            run([sys.executable, "-I", os.path.join(HERE, "run_ort.py"),
                 "--label", label + "-ort", "--onnx", onnx_dir,
                 "--manifest", os.path.join(models[rate], "manifest.json"),
                 "--numpy-run", out, "--data", npz, "--out", out + "-ort",
                 "--record-hostname"])
        if "evaluate" not in skip:
            for split in ("confirm", "select"):
                run([sys.executable, "-I", os.path.join(HERE, "evaluate.py"),
                     "--run", out, "--split", split, "--data", npz])
            for split in ("confirm", "select"):
                run([sys.executable, "-I", os.path.join(HERE, "evaluate.py"),
                     "--run", out + "-ort", "--split", split, "--data", npz])

    if "diag" not in skip:
        run([sys.executable, "-I", os.path.join(HERE, "run_diagnostics.py"),
             "--runs", *[os.path.join(RESULTS, f"am{r}-{args.device_label}")
                         for r in RATES],
             "--data", RATES["16"]])

    if "tables" not in skip:
        run([sys.executable, "-I", os.path.join(HERE, "make_dataset_table.py"),
             "--data", RATES["16"]])
        run([sys.executable, "-I", os.path.join(HERE, "make_dataset_table.py"),
             "--data", RATES["8"]])
        run([sys.executable, "-I", os.path.join(HERE, "make_tables.py")])


if __name__ == "__main__":
    main()
