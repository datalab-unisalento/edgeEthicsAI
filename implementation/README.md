# Implementation: paired measurement and decision rule

Reference implementation of the protocol (paper Sec. 07) and the decision rule (Sec. 06), with a pilot on edge boards. numpy only, so the same code runs on the boards in `../edge-devices/`.

## What is implemented

| Paper | Code |
|---|---|
| Harm vector, $\Delta^F_g$, disparity, flips $\Phi_g$ (L1) | `edgeethics/metrics.py` |
| Agreement $\Agr_g$, faithfulness indicators $\Faith^\mu_g$ (L1) | `edgeethics/metrics.py`, `scripts/run_device.py` |
| $\Conf(c)$: Dirichlet posterior, Jeffreys prior, frequentist comparison (L4) | `edgeethics/confidence.py` |
| Interval $[\underline C,\overline C]$ and three-way decision (L5) | `edgeethics/confidence.py`, `edgeethics/evaluate.py` |
| Paired protocol P1 (reference on target hardware), P2 (per-example outputs), P4 (platform record), P6 (frontier) | `scripts/run_device.py`, `scripts/evaluate.py` |
| P3 diagnostics beyond the requirements (calibration, threshold-free, flip direction, recourse, privacy, robustness) | `edgeethics/diagnostics.py`, `scripts/run_diagnostics.py` |

The pilot uses UCI Adult (income > 50K) with groups sex x race. It is a substitute for the keyword-spotting case study, which remains planned.

## Pipeline

```
python3 -I scripts/prepare_adult.py        # downloads UCI Adult, writes data/cache/adult.npz (git-ignored)
python3 -I scripts/build_candidates.py     # reference + candidates -> models/
python3 -I scripts/run_device.py --label NAME --out results/NAME   # on each board (or locally)
python3 -I scripts/evaluate.py --run results/NAME --split confirm  # decisions per board
python3 -I scripts/run_diagnostics.py      # extended diagnostics -> results/*/diagnostics.json
python3 -I scripts/make_tables.py          # LaTeX tables -> ../paper/generated/
bash deploy/run_all.sh                     # copy to every board in deploy/hosts.tsv, run, fetch
python3 -m unittest discover -s tests -v   # tests, including the paper's worked example
```

## Extended diagnostics (edgeethics/diagnostics.py)

The requirements above decide *whether* a candidate passes; these diagnostics say *how* it differs, per group (paper P3). They are written to `results/<run>/diagnostics.json` (from the stored per-example outputs) and `results/model-diagnostics.json` (once, with the numpy forward pass of the shared weights):

- **Calibration**: per-group Brier score and ECE (equal-count bins).
- **Threshold-free**: per-group ROC-AUC, selection rate and its shift, end-state FNR/FPR and the equalized-odds gaps across groups. Separates "the decisions moved" from "the scores moved".
- **Flip direction**: decomposes $\Phi_g$ into benefit-to-harm and harm-to-benefit, further into added FN / added FP / recovered FN / recovered FP per group.
- **Uncertainty**: paired percentile bootstrap intervals of $\Delta$FNR$_g$ and $\Delta$FPR$_g$ (2000 resamples).
- **Recourse** (eq. recourse): single-change counterfactual cost on wrongly refused people, with the share for whom no single change of an actionable input suffices. Actionable inputs: capital gain/loss, hours per week, workclass and occupation categories (stated modeling choice).
- **Privacy**: confidence-threshold membership-inference attack AUC per group (members = training split, non-members = confirmation split).
- **Robustness**: decision flips under Gaussian input noise ($\sigma \in \{0.05, 0.1, 0.2\}$), per group.
- **Latency percentiles**: `timing.json` now records p95/p99 next to the median (see `run_device.py`, `run_ort.py`).

## Runs

- `results/asus-nuc14`: pilot run locally on the ASUS NUC 14 (Intel Core Ultra 7 155H, 22 threads), the reference host for the hardware-drift check. Energy is not readable without root (RAPL), so latency is the proxy.
- Boards in `deploy/hosts.tsv` need key-based SSH for `msaad` (`ssh-copy-id -p PORT msaad@HOST`). `run_all.sh` skips any board without it.

## Limits

- Candidates are quantized weights dequantized at load time (float32 forward). No integer kernels are used, so latency does not show a speed-up from quantization. The paper's energy term needs an integer runtime for that.
- Energy is metered only where RAPL is exposed (Intel boards). Elsewhere the decision uses latency as the proxy $E(c)$, and the tables say so.
- Explanation requirements enter $\Conf$ through a nonparametric bootstrap over examples, combined with the fairness posterior by the Fréchet bounds. This is conservative, not a joint posterior.
- The procedural preconditions $G_i$ are assumed satisfied (runtime, seeds and predictions are logged); they are not verified.
- One training seed, one dataset, one confirmation split.

## ONNX Runtime runs (int8 on a real runtime)

The numpy pilot simulates int8. To check the deployed int8 path, the candidates are also exported to ONNX and run with ONNX Runtime on each device:

```bash
# local, once: float graphs for every candidate and static QDQ int8 graphs (calibrated on the select split)
python3 -I scripts/export_onnx.py                       # needs onnx, onnxruntime
# per device: numpy run first (explanation indicators come from it), then the ONNX Runtime run
python3 -I scripts/run_device.py --label NAME --out results/NAME --record-hostname
python3 -I scripts/run_ort.py --label NAME --numpy-run results/NAME --out results/NAME-ort --record-hostname
# evaluate both, then regenerate the paper tables
python3 -I scripts/evaluate.py --run results/NAME --split confirm
python3 -I scripts/evaluate.py --run results/NAME-ort --split confirm
python3 -I scripts/make_tables.py
```

ONNX Runtime does not give gradients, so rho and faithfulness come from the numpy run on the same device. int4 is numpy-only. Boards used: asus-nuc14 (local), raspberry-pi3b, raspberry-pi4b, raspberry-pi5, jetson-agx-orin (CPU; ONNX Runtime 1.16.3 there, 1.32.0 elsewhere, recorded in each host.json).

## Second pilot: CivilComments and a pre-trained language model (hf/)

A second pilot with the same protocol (paper Sec. 07, "Second pilot"): the reference is `unitary/toxic-bert` (BERT-base, toxic-head sigmoid) and the confirmation set is WILDS CivilComments (a real domain shift for the Wikipedia-trained reference). Groups are female/male by Black/White from the identity columns (identity *mentioned*, not author identity); rows mentioning both sexes or both races are excluded so the groups are disjoint. Build, then run on a device:

```bash
/tmp/hfenv/bin/python hf/prepare_civilcomments.py   # needs datasets+transformers; writes hf/data/civilcomments.npz
/tmp/hfenv/bin/python hf/build_models.py            # needs torch; writes hf/models/*.onnx (git-ignored) + manifest + export_check
/tmp/hfenv/bin/python hf/run_device_hf.py --label NAME --out results/hf-NAME --record-hostname   # numpy + onnxruntime only
python3 -I scripts/evaluate.py --run results/hf-NAME --split confirm --data hf/data/civilcomments.npz
python3 -I scripts/run_diagnostics.py --runs results/hf-NAME
python3 -I scripts/make_tables.py && python3 -I hf/make_dataset_table.py
```

Differences from the Adult pilot:

- Candidates: prune50, prune80, static QDQ int8 (reduce_range, calibrated on the selection split), prune80_int8, plus a DistilBERT toxicity model as a *separate model* row (P5). No int4 (no ONNX path at this size).
- Explanations are occlusion-based (remove a token, signed change of the toxic score), so they work on the deployed int8 graph; agreement, comprehensiveness and sufficiency are computed on a seeded subsample of 32 rows per group (NaN elsewhere; `evaluate.py` handles this).
- Recourse, the membership-inference attack and the noise sweep are not computed for this pilot (no actionable-feature decomposition, no training split of ours, no meaningful Gaussian input noise).
- A run-time parity check compares the float reference against the probe probabilities recorded in `hf/models/export_check.json`, so a wrong file or head index fails immediately (this caught a wrong-head bug during development).

Findings (NUC, single run): int8 is the only faster candidate (batch 39 vs 60 ms/row) but loses 14pp AUC and adds +39pp worst-group ΔFNR (bootstrap [+26.8,+51.8]); 80% pruning adds +39pp; the combination loses 23pp AUC. Occlusion agreement collapses (0.03 for int8) so every candidate is rejected at the explanation requirements. The DistilBERT row at the same 0.5 threshold flags 86pp more comments. Adult stays the small reproducible baseline.
