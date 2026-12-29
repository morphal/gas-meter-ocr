"""Stage 5: digit classifiers.

Contract: classify(crops float32[N,32,20] in [0,1], bright background) -> float32[N,12],
rows sum to 1.  No flooring here; the decoder floors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .segments import TEMPLATES, SEG_NAMES

# Hard-coded sampling slices (r0, r1, c0, c1) for the 20x32 crop with margin 0.20.
# Derived from SEG_BOXES by segments.derive_slices(); a test asserts they agree.
SLICES = {
    "a": (5, 7, 7, 13), "g": (15, 17, 7, 13), "d": (25, 27, 7, 13),
    "f": (8, 14, 3, 6), "b": (8, 14, 14, 17), "e": (18, 24, 3, 6), "c": (18, 24, 14, 17),
}
_HORIZONTAL = "agd"


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


class SegmentClassifier:
    """A: measure darkness of the seven segment regions, compare with the class patterns."""

    def __init__(self, beta=12.0, other_distance=0.8, seg_lo=0.15, seg_hi=0.65,
                 temperature=1.0):
        self.beta = beta
        self.other_distance = other_distance
        self.seg_lo, self.seg_hi = seg_lo, seg_hi
        self.temperature = temperature

    def segment_scores(self, crops):
        crops = np.asarray(crops, np.float32)
        n, h, w = crops.shape
        bg = np.percentile(crops.reshape(n, -1), 90, axis=1)[:, None, None]
        dark = np.clip((bg - crops) / np.maximum(bg, 0.25), 0, 1)
        raw = np.zeros((n, 7), np.float32)
        for j, s in enumerate(SEG_NAMES):
            r0, r1, c0, c1 = SLICES[s]
            best = np.full(n, -1.0, np.float32)
            for d in (-1, 0, 1):
                if s in _HORIZONTAL:
                    a, b = max(r0 + d, 0), min(r1 + d, h)
                    m = dark[:, a:b, c0:c1].mean(axis=(1, 2))
                else:
                    a, b = max(c0 + d, 0), min(c1 + d, w)
                    m = dark[:, r0:r1, a:b].mean(axis=(1, 2))
                best = np.maximum(best, m)
            raw[:, j] = best
        return np.clip((raw - self.seg_lo) / (self.seg_hi - self.seg_lo), 0, 1)

    def classify(self, crops):
        s = self.segment_scores(crops)                       # [N,7]
        dist = np.abs(s[:, None, :] - TEMPLATES[None]).sum(axis=2)  # [N,11]
        logits = np.empty((len(s), 12), np.float64)
        logits[:, :10] = -self.beta * dist[:, :10]
        logits[:, 10] = -self.beta * dist[:, 10]
        logits[:, 11] = -self.beta * self.other_distance
        return softmax(logits, self.temperature)

    __call__ = classify


class CnnClassifier:
    """B: small CNN exported as ONNX (logits [N,12] in CLASS_NAMES order)."""

    def __init__(self, model_path, temperature=1.0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), so,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.temperature = temperature
        side = Path(str(model_path) + ".json")
        alt = Path(model_path).with_suffix(".json")
        for p in (side, alt):
            if p.exists():
                t = json.loads(p.read_text(encoding="utf-8")).get("temperature")
                if t is not None:
                    self.temperature = float(t)
                break

    def classify(self, crops):
        x = np.ascontiguousarray(np.asarray(crops, np.float32)[:, None, :, :])
        logits = self.session.run(None, {self.input_name: x})[0]
        return softmax(logits, self.temperature)

    __call__ = classify


def make_classifier(cfg):
    if cfg.classifier == "cnn":
        if not cfg.cnn_model_path:
            raise ValueError("classifier 'cnn' requires cnn_model_path")
        return CnnClassifier(cfg.cnn_model_path, cfg.temperature)
    if cfg.classifier != "segment":
        raise ValueError(f"unknown classifier {cfg.classifier!r}")
    return SegmentClassifier(cfg.seg_beta, cfg.seg_other_distance, cfg.seg_lo, cfg.seg_hi,
                             cfg.temperature)
