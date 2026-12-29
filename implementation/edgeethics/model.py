"""Numpy-only two-layer MLP, compression operators and gradient-x-input attributions.

Deliberately dependency-light (numpy only) so that the same code runs on the
edge boards in edge-devices/. The network is

    a = X W1 + b1,  h = relu(a),  z = h W2 + b2,  p = sigmoid(z).

Compression operators
    prune(params, s)        per-layer unstructured magnitude pruning, sparsity s
    quantize(params, bits)  per-tensor symmetric post-training quantization of
                            the weight matrices (biases stay float32)
Quantized candidates are stored as integers plus a scale and dequantized once
at load time, so the on-disk weights are smaller while the forward pass is
float32 (the paper's protocol P4 records this runtime choice).
"""
from __future__ import annotations

import numpy as np

WEIGHT_KEYS = ("W1", "W2")
ALL_KEYS = ("W1", "b1", "W2", "b2")


def init_params(d_in: int, hidden: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2.0 / d_in), (d_in, hidden)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "W2": rng.normal(0, np.sqrt(1.0 / hidden), (hidden, 1)).astype(np.float32),
        "b2": np.zeros(1, dtype=np.float32),
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty(z.shape, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def forward(params: dict, X: np.ndarray):
    """Return (probabilities, pre-activations a) for a batch X of shape (n, d)."""
    a = X @ params["W1"] + params["b1"]
    h = np.maximum(a, 0.0)
    z = (h @ params["W2"] + params["b2"]).ravel()
    return _sigmoid(z), a


def predict_proba(params: dict, X: np.ndarray) -> np.ndarray:
    return forward(params, X)[0]


def predict(params: dict, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (predict_proba(params, X) >= threshold).astype(np.uint8)


def gradxinput(params: dict, X: np.ndarray) -> np.ndarray:
    """Attribution phi(x) = x * dp/dx for the predicted probability p(x)."""
    p, a = forward(params, X)
    gate = (a > 0).astype(np.float32) * params["W2"].ravel()[None, :]  # (n, h)
    dz_dx = gate @ params["W1"].T                                       # (n, d)
    dp_dx = (p * (1.0 - p)).astype(np.float32)[:, None] * dz_dx
    return (dp_dx * X).astype(np.float32)


def train(X: np.ndarray, y: np.ndarray, hidden: int = 64, epochs: int = 30,
          lr: float = 1e-2, batch: int = 256, weight_decay: float = 1e-4,
          seed: int = 0) -> dict:
    """Mini-batch Adam on the binary cross-entropy (numpy only)."""
    params = init_params(X.shape[1], hidden, seed)
    rng = np.random.default_rng(seed + 1)
    m = {k: np.zeros(v.shape, dtype=np.float64) for k, v in params.items()}
    v = {k: np.zeros(p.shape, dtype=np.float64) for k, p in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    n = X.shape[0]
    yf = y.astype(np.float64)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            xb, yb = X[idx].astype(np.float64), yf[idx]
            pW1, pb1 = params["W1"].astype(np.float64), params["b1"].astype(np.float64)
            pW2, pb2 = params["W2"].astype(np.float64), params["b2"].astype(np.float64)
            a = xb @ pW1 + pb1
            h = np.maximum(a, 0.0)
            p = _sigmoid((h @ pW2 + pb2).ravel())
            dz = ((p - yb) / len(idx))[:, None]
            grads = {
                "W2": h.T @ dz + weight_decay * pW2,
                "b2": dz.sum(0),
            }
            dh = (dz @ pW2.T) * (a > 0)
            grads["W1"] = xb.T @ dh + weight_decay * pW1
            grads["b1"] = dh.sum(0)
            step += 1
            for k in ALL_KEYS:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                mhat = m[k] / (1 - beta1 ** step)
                vhat = v[k] / (1 - beta2 ** step)
                params[k] = (params[k].astype(np.float64)
                             - lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)
    return params


def prune(params: dict, sparsity: float) -> dict:
    """Zero the smallest-magnitude fraction `sparsity` of each weight matrix."""
    out = {k: v.copy() for k, v in params.items()}
    if sparsity <= 0:
        return out
    for k in WEIGHT_KEYS:
        w = out[k]
        thr = np.quantile(np.abs(w), sparsity)
        out[k] = np.where(np.abs(w) <= thr, 0.0, w).astype(np.float32)
    return out


def quantize(params: dict, bits: int) -> dict:
    """Per-tensor symmetric post-training quantization of the weight matrices.

    Returns integer arrays under '<key>_q', scales under '<key>_scale', and
    float32 biases.
    """
    qmax = 2 ** (bits - 1) - 1
    out = {"b1": params["b1"].copy(), "b2": params["b2"].copy()}
    for k in WEIGHT_KEYS:
        w = params[k].astype(np.float64)
        scale = max(float(np.max(np.abs(w))), 1e-12) / qmax
        out[f"{k}_q"] = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
        out[f"{k}_scale"] = np.float32(scale)
    out["bits"] = np.int64(bits)
    return out


def dequantize(qparams: dict) -> dict:
    """Float32 weights from a quantized dict (done once, at load time)."""
    return {
        "W1": (qparams["W1_q"].astype(np.float32) * qparams["W1_scale"]).astype(np.float32),
        "b1": qparams["b1"].astype(np.float32),
        "W2": (qparams["W2_q"].astype(np.float32) * qparams["W2_scale"]).astype(np.float32),
        "b2": qparams["b2"].astype(np.float32),
    }


def save_candidate(path, arrays: dict) -> None:
    np.savez_compressed(path, **arrays)


def load_candidate(path) -> dict:
    """Load a candidate written by save_candidate and return float32 params."""
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    if "W1_q" in arrays:
        return dequantize(arrays)
    return {k: arrays[k].astype(np.float32) for k in ALL_KEYS}


def nonzero_fraction(params: dict) -> float:
    total = sum(params[k].size for k in WEIGHT_KEYS)
    nz = sum(int(np.count_nonzero(params[k])) for k in WEIGHT_KEYS)
    return nz / total
