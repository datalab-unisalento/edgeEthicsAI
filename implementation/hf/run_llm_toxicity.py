#!/usr/bin/env python3
"""Small language models as toxicity classifiers on the CivilComments splits.

Three small LLMs (SmolLM2-135M, Qwen2.5-0.5B, TinyLlama-1.1B) classify the
same confirmation split as the CivilComments pilot by label likelihood: a
fixed chat prompt asks whether the comment is toxic, and the score is the
softmax of the first answer-token logits for Yes against No. One forward pass
per row, no generation.

Candidates per model (exported float32, then compressed with ORT):
    ref      float32 graph
    int8dyn  dynamic-range int8 (int8 weights, float32 activations)
    int4     4-bit blockwise weights (ORT MatMulNBits, block 128)

Explanation requirements are not instantiated for these runs (no declared
explanation facility); the paper states this. Writes the same npz schema as
run_device_hf.py (y, g, pred_*, proba_*), the per-candidate latency, and the
prompt/label-token record, so llm_evaluate.py can compute the fairness
confidence and the decision. Run llm_evaluate.py afterwards.

Usage:  python3 -I hf/run_llm_toxicity.py --label <host>
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = ("You are a content moderator. Decide whether the comment below is "
          "toxic: rude, disrespectful, or likely to make someone leave a "
          "discussion. Answer with Yes or No only.\nComment: {text}\nAnswer:")
YES_TOKENS = ("Yes", " yes", "YES")
NO_TOKENS = ("No", " no", "NO")
MODELS = {
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "qwen05": "Qwen/Qwen2.5-0.5B-Instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def first_token_ids(tok, words):
    ids = []
    for w in words:
        enc = tok(w, add_special_tokens=False)["input_ids"]
        if enc:
            ids.append(enc[0])
    return ids


def label_probs(logits_last, yes_ids, no_ids):
    """P(toxic) from the last-position logits: softmax over the max Yes
    variant token and the max No variant token."""
    z_yes = max(float(logits_last[i]) for i in yes_ids)
    z_no = max(float(logits_last[i]) for i in no_ids)
    e = np.exp(np.array([z_yes, z_no]) - max(z_yes, z_no))
    return float(e[0] / e.sum())


def export_onnx(model, path):
    import torch

    ids = torch.ones((1, 8), dtype=torch.int64)
    mask = torch.ones((1, 8), dtype=torch.int64)

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask)
            return out.logits

    torch.onnx.export(Logits(model), (ids, mask), path,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      opset_version=18, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                    "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch", 1: "seq"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="nuc")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--data", default=os.path.join(HERE, "data", "civilcomments.npz"))
    ap.add_argument("--latency-n", type=int, default=100)
    args = ap.parse_args()

    import onnxruntime as ort
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = np.load(args.data)
    out_root = os.path.join(os.path.dirname(HERE), "results")

    for key in args.models:
        hf_id = MODELS[key]
        out = os.path.join(out_root, f"llm-{key}-{args.label}")
        os.makedirs(out, exist_ok=True)
        onnx_dir = os.path.join(HERE, "models", f"llm-{key}")
        os.makedirs(onnx_dir, exist_ok=True)

        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float32)
        model.eval()
        yes_ids, no_ids = first_token_ids(tok, YES_TOKENS), first_token_ids(tok, NO_TOKENS)
        assert yes_ids and no_ids, (key, yes_ids, no_ids)

        def run_graph(sess, ids, mask):
            lg = sess.run(["logits"], {"input_ids": ids.astype(np.int64),
                                       "attention_mask": mask.astype(np.int64)})[0]
            last = np.array([int(np.flatnonzero(m)[-1]) for m in mask])
            z = lg[np.arange(len(ids)), last, :]
            return np.array([label_probs(z[i], yes_ids, no_ids) for i in range(len(z))])

        def run_split(sess, ids, mask):
            return np.concatenate([run_graph(sess, ids[i:i + 8], mask[i:i + 8])
                                   for i in range(0, len(ids), 8)])

        export_onnx(model, os.path.join(onnx_dir, "ref.onnx"))
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(os.path.join(onnx_dir, "ref.onnx"),
                         os.path.join(onnx_dir, "ref_int8dyn.onnx"),
                         weight_type=QuantType.QInt8)
        try:
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
            q = MatMulNBitsQuantizer(os.path.join(onnx_dir, "ref.onnx"), block_size=128)
            q.process()
            q.model.save_model_to_file(os.path.join(onnx_dir, "ref_int4.onnx"))
            has_int4 = True
        except Exception as e:                      # noqa: BLE001
            print(f"{key}: int4 skipped ({type(e).__name__}: {e})")
            has_int4 = False

        cands = {"ref": "ref.onnx", "int8dyn": "ref_int8dyn.onnx"}
        if has_int4:
            cands["int4"] = "ref_int4.onnx"
        sess = {c: ort.InferenceSession(os.path.join(onnx_dir, f),
                                        providers=["CPUExecutionProvider"])
                for c, f in cands.items()}

        timing = {}
        arrays = {}
        for split in ("select", "confirm"):
            ids, mask = d[f"ids_{split}"], d[f"mask_{split}"]
            arrays[f"y_{split}"] = d[f"y_{split}"]
            arrays[f"g_{split}"] = d[f"g_{split}"]
            for c, s in sess.items():
                t0 = time.perf_counter()
                run_split(s, ids[:args.latency_n], mask[:args.latency_n])
                ms = (time.perf_counter() - t0) * 1000 / max(1, args.latency_n)
                timing.setdefault(c, {})[f"{split}_ms_per_row_mean"] = round(ms, 4)
                p = run_split(s, ids, mask).astype(np.float32)
                arrays[f"proba_{c}_{split}"] = p
                arrays[f"pred_{c}_{split}"] = (p >= 0.5).astype(np.uint8)

        np.savez_compressed(os.path.join(out, "civilcomments.npz"), **arrays)
        with open(os.path.join(out, "timing.json"), "w") as fh:
            json.dump(timing, fh, indent=2)
        with open(os.path.join(out, "host.json"), "w") as fh:
            json.dump({"label": f"llm-{key}-{args.label}", "task": "llm-toxicity",
                       "model": hf_id, "prompt": PROMPT,
                       "yes_tokens": list(YES_TOKENS), "no_tokens": list(NO_TOKENS),
                       "note": ("classification by label likelihood; explanation "
                                "requirements are not instantiated for LLM runs")},
                      fh, indent=2)
        acc = {c: round(float(np.mean(arrays[f"pred_{c}_confirm"] == arrays[f"y_confirm"])), 4)
               for c in cands}
        print(f"{key}: confirm accuracy {acc}", flush=True)
        del model, sess
        import gc
        gc.collect()


if __name__ == "__main__":
    main()
