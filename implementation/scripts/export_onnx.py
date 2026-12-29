#!/usr/bin/env python3
"""Export every pilot candidate to ONNX for a real runtime (ONNX Runtime on the boards).

For each candidate in models/manifest.json (except int4, which has no ONNX Runtime
kernel path in this pilot):
    models/onnx/<name>.onnx       float32 graph, weights as stored in models/<name>.npz
    models/onnx/<name>_qdq.onnx  static QDQ graph: int8 weights (symmetric, per tensor),
                                  uint8 activations (asymmetric, ORT default for ReLU
                                  outputs), calibrated on the selection split only
The float graph is checked against the numpy forward pass; the int8 graph is
checked against the float graph on the confirmation split.

Needs: numpy, onnx, onnxruntime (see deploy/README.md). Runs on the local machine.
Usage: python3 -I scripts/export_onnx.py
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics import model as M  # noqa: E402

OUT = os.path.join(ROOT, "models", "onnx")
DATA = os.path.join(ROOT, "data", "cache", "adult.npz")
OPSET = 13


def build_float_graph(p: dict, d_in: int, path: str):
    W1 = numpy_helper.from_array(p["W1"].astype(np.float32), "W1")
    b1 = numpy_helper.from_array(p["b1"].astype(np.float32), "b1")
    W2 = numpy_helper.from_array(p["W2"].astype(np.float32), "W2")
    b2 = numpy_helper.from_array(p["b2"].astype(np.float32), "b2")
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["a0"]),
        helper.make_node("Add", ["a0", "b1"], ["a"]),
        helper.make_node("Relu", ["a"], ["h"]),
        helper.make_node("MatMul", ["h", "W2"], ["z0"]),
        helper.make_node("Add", ["z0", "b2"], ["z"]),
        helper.make_node("Sigmoid", ["z"], ["proba"]),
    ]
    graph = helper.make_graph(
        nodes, "edge_mlp",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", d_in])],
        [helper.make_tensor_value_info("proba", TensorProto.FLOAT, ["N", 1])],
        [W1, b1, W2, b2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


class Calib(CalibrationDataReader):
    def __init__(self, X, batch=256):
        self.batches = iter([{"X": X[i:i + batch].astype(np.float32)} for i in range(0, len(X), batch)])

    def get_next(self):
        return next(self.batches, None)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--onnx", default=os.path.join(ROOT, "models", "onnx"))
    ap.add_argument("--data", default=DATA)
    args = ap.parse_args()
    os.makedirs(args.onnx, exist_ok=True)
    data = np.load(args.data)
    X_sel, X_conf = data["X_select"].astype(np.float32), data["X_confirm"].astype(np.float32)
    d_in = X_sel.shape[1]
    with open(os.path.join(args.models, "manifest.json")) as fh:
        names = [n for n in json.load(fh) if n != "int4"]
    report = {}
    for n in names:
        params = M.load_candidate(os.path.join(args.models, f"{n}.npz"))
        fp = os.path.join(args.onnx, f"{n}.onnx")
        build_float_graph(params, d_in, fp)
        sess = ort.InferenceSession(fp, providers=["CPUExecutionProvider"])
        p_ort = sess.run(["proba"], {"X": X_conf})[0].ravel()
        p_np = M.predict_proba(params, X_conf)
        entry = {"float_max_abs_diff_vs_numpy": float(np.max(np.abs(p_ort - p_np)))}
        if n.endswith("int8") or n == "int8":
            qp = os.path.join(args.onnx, f"{n}_qdq.onnx")
            quantize_static(fp, qp, Calib(X_sel), quant_format=QuantFormat.QDQ,
                            per_channel=False, activation_type=QuantType.QUInt8,
                            weight_type=QuantType.QInt8,
                            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
            qs = ort.InferenceSession(qp, providers=["CPUExecutionProvider"])
            q = qs.run(["proba"], {"X": X_conf})[0].ravel()
            entry["int8_max_abs_diff_vs_float_ort"] = float(np.max(np.abs(q - p_ort)))
            entry["int8_pred_agreement_vs_float_ort"] = float(np.mean((q >= 0.5) == (p_ort >= 0.5)))
        report[n] = entry
        print(n, entry, flush=True)
    with open(os.path.join(args.onnx, "export_check.json"), "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
