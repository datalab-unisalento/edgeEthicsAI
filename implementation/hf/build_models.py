#!/usr/bin/env python3
"""Build the compressed candidates for the CivilComments pilot (HF models).

Reference: unitary/toxic-bert (BERT-base-uncased, Apache-2.0), trained by
Unitary on Wikipedia/Jigsaw comments; the toxic head (sigmoid) is the score.
The same compression operators as the Adult pilot are applied to this one
fixed reference (paper P5: one reference, procedures applied by us):

    ref            float32 ONNX graph
    prune50/80     per-tensor unstructured magnitude pruning, dense inference
    int8           static QDQ int8 (int8 weights, uint8 activations,
                   reduce_range, calibrated on the selection split)
    prune80_int8   prune80 followed by int8

Plus one clearly separate model, not a compression of the reference:
    distilbert     agi-css/distilbert-base-uncased-finetuned-toxicity
                   (binary toxicity on DistilBERT-base; a different training
                   recipe and architecture, reported as its own row)

All candidates are exported to ONNX in hf/models/ (git-ignored); devices run
them with onnxruntime, numpy only. manifest.json and export_check.json are
committed. Verifies that the DistilBERT tokenizer agrees with the reference
tokenizer on a probe sentence, and records parity checks on 64 rows.

Usage:  python3 -I hf/build_models.py
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
MAX_LEN = 128

LINEAR_SUFFIXES = (".weight",)          # prune weights only, biases untouched


def prune_state_dict(sd: dict, sparsity: float) -> dict:
    """Per-tensor magnitude pruning: zero the smallest |w| fraction of every
    2-D .weight tensor, including embedding tables (mirrors edgeethics.model.prune)."""
    out = dict(sd)
    if sparsity <= 0:
        return out
    n_pruned = 0
    for k, v in out.items():
        if k.endswith(LINEAR_SUFFIXES) and v.dim() == 2:
            thr = torch.quantile(v.abs().flatten().float(), sparsity)
            out[k] = torch.where(v.abs() <= thr, torch.zeros_like(v), v)
            n_pruned += 1
    return out


def export_onnx(model, path: str, n_out: int):
    ids = torch.ones((2, MAX_LEN), dtype=torch.int64)
    mask = torch.ones((2, MAX_LEN), dtype=torch.int64)
    # the legacy TorchScript exporter: the ORT quantizers' shape inference
    # rejects graphs from the dynamo exporter ("inferred shape and existing
    # shape differ")
    torch.onnx.export(model, (ids, mask), path,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      opset_version=18, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"},
                                    "logits": {0: "batch"}})
    # the dynamo exporter writes weights to <path>.data; fold them back in so
    # each candidate is a single file the boards can load
    import onnx
    from onnx.external_data_helper import convert_model_from_external_data
    onnx.checker.load_external_data_for_model = onnx.external_data_helper.load_external_data_for_model
    m = onnx.load(path, load_external_data=True)
    convert_model_from_external_data(m)
    # the boards run onnxruntime 1.16.3 (Jetson), which supports IR version <= 9
    m.ir_version = min(m.ir_version, 9)
    onnx.save(m, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="unitary/toxic-bert")
    ap.add_argument("--distilbert", default="agi-css/distilbert-base-uncased-finetuned-toxicity")
    ap.add_argument("--data", default=os.path.join(HERE, "data", "civilcomments.npz"))
    ap.add_argument("--check-n", type=int, default=64)
    ap.add_argument("--sparsities", type=float, nargs="*", default=[0.3, 0.5, 0.8])
    args = ap.parse_args()
    os.makedirs(MODELS, exist_ok=True)

    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quant_pre_process,
                                          quantize_dynamic, quantize_static)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = np.load(args.data)
    cal_ids = d["ids_calib"][: args.check_n]
    cal_mask = d["mask_calib"][: args.check_n]

    tok = AutoTokenizer.from_pretrained(args.reference)
    model = AutoModelForSequenceClassification.from_pretrained(args.reference)
    model.eval()
    print(f"reference {args.reference}: id2label {model.config.id2label}")
    tox_idx = next(int(i) for i, lbl in model.config.id2label.items() if lbl == "toxic")

    manifest = {"ref": {"source": args.reference, "head": {"type": "sigmoid", "idx": tox_idx},
                        "task": "toxicity (toxic head)", "files": {}}}
    # the float graphs
    sd_ref = {k: v.clone() for k, v in model.state_dict().items()}
    for name, sd in [("ref", sd_ref)] + [(f"prune{int(s * 100)}", prune_state_dict(sd_ref, s))
                                         for s in args.sparsities]:
        manifest.setdefault(name, {"source": args.reference,
                                   "head": {"type": "sigmoid", "idx": tox_idx},
                                   "task": "toxicity (toxic head)", "files": {}})
        if name != "ref":
            model.load_state_dict(sd)
        path = os.path.join(MODELS, f"{name}.onnx")
        export_onnx(model, path, model.config.num_labels)
        manifest[name]["files"]["float"] = os.path.basename(path)
        n_params = sum(v.numel() for k, v in sd.items() if k.endswith(LINEAR_SUFFIXES) and v.dim() == 2)
        n_zero = sum(int((v == 0).sum()) for k, v in sd.items() if k.endswith(LINEAR_SUFFIXES) and v.dim() == 2)
        manifest[name]["zero_fraction"] = round(n_zero / n_params, 4)
        if name.startswith("prune"):
            manifest[name]["sparsity_target"] = float(name.replace("prune", "")) / 100
            manifest[name]["note"] = ("competent recipe (low sparsity)" if name == "prune30"
                                      else "one-shot pruning without recovery fine-tuning")
        print(f"exported {name}: zero fraction {manifest[name]['zero_fraction']}")
    model.load_state_dict(sd_ref)                              # restore pristine weights

    # static QDQ int8 of ref and prune80, calibrated on the selection split
    # (per-tensor weights: the recipe the paper's CivilComments pilot shows to
    # be fragile); int8pc below is the same with per-channel weights
    class Reader(CalibrationDataReader):
        def __init__(self, ids, mask, batch=16):
            self.items = [{"input_ids": torch.as_tensor(ids[i:i + batch]),
                           "attention_mask": torch.as_tensor(mask[i:i + batch])}
                          for i in range(0, len(ids), batch)]
            self.i = 0

        def get_next(self):
            if self.i >= len(self.items):
                return None
            out = self.items[self.i]
            self.i += 1
            return {"input_ids": out["input_ids"].numpy().astype(np.int64),
                    "attention_mask": out["attention_mask"].numpy().astype(np.int64)}

    reader = Reader(d["ids_calib"], d["mask_calib"])           # full 512 rows
    for name in ("ref", "prune80"):
        pre = os.path.join(MODELS, f"{name}_pre.onnx")
        quant_pre_process(os.path.join(MODELS, f"{name}.onnx"), pre,
                          skip_symbolic_shape=True)
        qpath = os.path.join(MODELS, f"{name}_int8.onnx")
        quantize_static(pre, qpath, Reader(d["ids_calib"], d["mask_calib"]),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=False,
                        reduce_range=True, calibrate_method=CalibrationMethod.MinMax)
        os.remove(pre)
        # quantize_static declares several unused opset domains (ai.onnx.ml 5,
        # training domains); onnxruntime 1.16 rejects the undeclared-version
        # imports even with no such nodes, so keep what the graph uses
        import onnx
        mq = onnx.load(qpath)
        used = {n.domain for n in mq.graph.node}
        kept = [o for o in mq.opset_import if o.domain in used or o.domain == "com.microsoft"]
        del mq.opset_import[:]
        for o in kept:
            mq.opset_import.append(o)
        mq.ir_version = min(mq.ir_version, 9)       # Jetson onnxruntime 1.16.3
        onnx.save(mq, qpath)
        manifest[name]["files"]["int8"] = os.path.basename(qpath)
        manifest[name]["int8_scheme"] = ("QDQ: int8 weights (symmetric per tensor, reduce_range), "
                                         "uint8 activations (asymmetric, MinMax), calibrated on "
                                         "the selection split (512 rows)")
        print(f"quantized {name} -> {qpath}")

    # the quantized graphs are candidates of their own (as in the Adult pilot)
    for cand, base, note in (("int8", "ref", "int8 of the reference weights"),
                             ("prune80_int8", "prune80", "int8 after 80% pruning")):
        manifest[cand] = {
            "source": manifest[base]["source"],
            "head": manifest[base]["head"],
            "task": manifest[base]["task"],
            "files": {"int8": manifest[base]["files"]["int8"]},
            "int8_scheme": manifest[base]["int8_scheme"],
            "note": note,
        }

    # competent candidates (the paper's CivilComments pilot shows the
    # per-tensor static recipe fragile; these are the standard fixes):
    # int8dyn  dynamic-range quantization (int8 weights, activations float32
    #          at runtime, no calibration data to mis-calibrate),
    # int8pc   static QDQ with per-channel int8 weights (same calibration rows),
    # prune30  30% one-shot pruning (dense inference), the low-sparsity variant
    dyn = os.path.join(MODELS, "ref_int8dyn.onnx")
    quantize_dynamic(os.path.join(MODELS, "ref.onnx"), dyn,
                     weight_type=QuantType.QInt8)
    manifest["int8dyn"] = {
        "source": manifest["ref"]["source"], "head": manifest["ref"]["head"],
        "task": manifest["ref"]["task"], "files": {"int8": "ref_int8dyn.onnx"},
        "int8_scheme": ("dynamic range: int8 weights (symmetric per tensor), "
                        "activations float32 at run time (no calibration data)"),
        "note": "competent recipe"}
    print(f"quantized dynamic-range -> {dyn}")

    qpc = os.path.join(MODELS, "ref_int8pc.onnx")
    pre = os.path.join(MODELS, "ref_pcpre.onnx")
    quant_pre_process(os.path.join(MODELS, "ref.onnx"), pre,
                      skip_symbolic_shape=True)
    quantize_static(pre, qpc, Reader(d["ids_calib"], d["mask_calib"]),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    reduce_range=False, calibrate_method=CalibrationMethod.MinMax)
    os.remove(pre)
    import onnx
    mq = onnx.load(qpc)
    used = {n.domain for n in mq.graph.node}
    kept = [o for o in mq.opset_import if o.domain in used or o.domain == "com.microsoft"]
    del mq.opset_import[:]
    for o in kept:
        mq.opset_import.append(o)
    mq.ir_version = min(mq.ir_version, 9)
    onnx.save(mq, qpc)
    manifest["int8pc"] = {
        "source": manifest["ref"]["source"], "head": manifest["ref"]["head"],
        "task": manifest["ref"]["task"], "files": {"int8": "ref_int8pc.onnx"},
        "int8_scheme": ("QDQ: int8 weights (symmetric per channel), uint8 "
                        "activations (asymmetric, MinMax), calibrated on the "
                        "selection split (512 rows)"),
        "note": "competent recipe"}
    print(f"quantized per-channel -> {qpc}")

    # prune30 is exported with the float graphs above (sparsities include 0.3)

    # the separate model (different training recipe and architecture, P5)
    if args.distilbert:
        try:
            tok2 = AutoTokenizer.from_pretrained(args.distilbert)
            probe = ["I will find you and hurt you badly.", "Have a wonderful day, thank you!"]
            a = tok(probe, padding=True, truncation=True, max_length=MAX_LEN)["input_ids"]
            b = tok2(probe, padding=True, truncation=True, max_length=MAX_LEN)["input_ids"]
            same = a == b
            m2 = AutoModelForSequenceClassification.from_pretrained(args.distilbert)
            m2.eval()
            id2label = m2.config.id2label
            if not same:
                raise ValueError(f"tokenizer mismatch with {args.distilbert}")
            export_onnx(m2, os.path.join(MODELS, "distilbert.onnx"), m2.config.num_labels)
            manifest["distilbert"] = {
                "source": args.distilbert, "task": "toxicity (binary)",
                "head": {"type": "softmax", "idx": 1}, "id2label": id2label,
                "note": ("different training recipe and architecture; reported as its own row, "
                         "not a compression of the reference (paper P5)"),
                "files": {"float": "distilbert.onnx"}}
            print(f"exported distilbert ({args.distilbert}); tokenizer matches the reference")
        except Exception as e:                                  # noqa: BLE001
            manifest["distilbert_error"] = f"{type(e).__name__}: {e}"
            print(f"distilbert skipped: {type(e).__name__}: {e}")

    # parity checks: torch vs ORT float, and each int8 graph against its own float graph
    feed = {"input_ids": cal_ids.astype(np.int64), "attention_mask": cal_mask.astype(np.int64)}
    with torch.no_grad():
        pt = torch.sigmoid(model(input_ids=torch.as_tensor(feed["input_ids"]),
                                 attention_mask=torch.as_tensor(feed["attention_mask"])).logits[:, tox_idx]).numpy()
    sess = lambda p: ort.InferenceSession(p, providers=["CPUExecutionProvider"])  # noqa: E731

    def tox_prob(path):
        lg = sess(path).run(["logits"], feed)[0]
        return 1.0 / (1.0 + np.exp(-lg[:, tox_idx]))

    pf = tox_prob(os.path.join(MODELS, "ref.onnx"))
    checks = {"n": int(len(cal_ids)), "torch_vs_ort_float_max_abs_dp": float(np.max(np.abs(pt - pf)))}
    for name in ("ref", "prune80"):
        pf_c = tox_prob(os.path.join(MODELS, f"{name}.onnx")) if name != "ref" else pf
        pq = tox_prob(os.path.join(MODELS, f"{name}_int8.onnx"))
        flips = int(((pq >= 0.5) != (pf_c >= 0.5)).sum())
        checks[f"{name}_int8_vs_float_max_abs_dp"] = float(np.max(np.abs(pq - pf_c)))
        checks[f"{name}_int8_vs_float_decision_flips"] = flips
    # the competent quantization recipes against the same float reference
    for tag in ("int8dyn", "int8pc"):
        pq = tox_prob(os.path.join(MODELS, f"ref_{tag}.onnx"))
        flips = int(((pq >= 0.5) != (pf >= 0.5)).sum())
        checks[f"{tag}_vs_float_max_abs_dp"] = float(np.max(np.abs(pq - pf)))
        checks[f"{tag}_vs_float_decision_flips"] = flips

    # semantic spot check of the head: the toxic score must be clearly higher
    # for a threatening sentence than for a polite one, on the ONNX graph with
    # the manifest's head. A wrong head index passes the parity check above
    # (both sides use the same index), so this catches it.
    probes = ["I will find you and hurt you badly.", "Have a wonderful day, thank you!"]
    enc = tok(probes, padding="max_length", truncation=True, max_length=128)
    probe_ids = np.asarray(enc["input_ids"], dtype=np.int64)
    probe_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
    sess0 = ort.InferenceSession(os.path.join(MODELS, "ref.onnx"), providers=["CPUExecutionProvider"])
    lg = sess0.run(["logits"], {"input_ids": probe_ids, "attention_mask": probe_mask})[0]
    pp = 1.0 / (1.0 + np.exp(-lg[:, tox_idx]))
    checks["head_spot_check"] = {
        "probes": probes,
        "toxic_head_idx": tox_idx,
        "ids": probe_ids.tolist(),
        "mask": probe_mask.tolist(),
        "probs": [float(v) for v in pp],
        "toxic_gt_polite": bool(pp[0] > pp[1] + 0.3),
    }
    if not checks["head_spot_check"]["toxic_gt_polite"]:
        raise SystemExit(f"head spot check failed: toxic head idx {tox_idx} does not "
                         f"separate the probe sentences: {pp}")
    with open(os.path.join(MODELS, "export_check.json"), "w") as fh:
        json.dump(checks, fh, indent=2)
    # which file each candidate RUNS on a device: the float graph for the
    # reference and the pruned candidates, the int8 graph for the quantized
    # ones (candidates whose name says int8; the reference is always the
    # float graph, protocol P1)
    for name, entry in manifest.items():
        if name == "distilbert_error" or "files" not in entry:
            continue
        if name.startswith("int8") or name.endswith("_int8"):
            entry["files"]["run"] = entry["files"]["int8"]
        else:
            entry["files"]["run"] = entry["files"]["float"]
    with open(os.path.join(MODELS, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    for f in sorted(os.listdir(MODELS)):
        if f.endswith(".onnx"):
            print(f"{f:24s} {os.path.getsize(os.path.join(MODELS, f)) / 1e6:8.1f} MB")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
