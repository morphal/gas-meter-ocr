"""Fit the softmax temperature of a classifier on labelled crops (numpy only).

Usage:  python tools/fit_temperature.py <crop_dir> [--config path/to/config.json]

<crop_dir> holds one sub-directory per class (0..9, blank, other) with 20x32 PNG crops, as
written by the dataset collector.  Minimises the negative log-likelihood over T in
[0.25, 8] by golden-section search and prints T.

NOTE: until real labelled crops exist the shipped temperature stays 1.0, so
confidence_pct is uncalibrated.  Crops collected by the pipeline from its own confident
results are biased towards easy cases; use a hand-labelled hold-out for the final value.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHI = (math.sqrt(5) - 1) / 2


def load_crops(root):
    import cv2
    from meter_ocr.types import CLASS_NAMES
    xs, ys = [], []
    for k, name in enumerate(CLASS_NAMES):
        for p in sorted((Path(root) / name).glob("*.png")):
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != (32, 20):
                continue
            xs.append(img.astype(np.float32) / 255.0)
            ys.append(k)
    if not xs:
        return np.zeros((0, 32, 20), np.float32), np.zeros(0, int)
    return np.stack(xs), np.array(ys)


def nll_for(classify_with_t, crops, labels, T):
    p = classify_with_t(crops, T)
    return float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12)).mean())


def golden_section(f, lo, hi, tol=1e-3):
    """Minimise f on [lo, hi] (searched in log space)."""
    a, b = math.log(lo), math.log(hi)
    c, d = b - PHI * (b - a), a + PHI * (b - a)
    fc, fd = f(math.exp(c)), f(math.exp(d))
    while abs(b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - PHI * (b - a)
            fc = f(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + PHI * (b - a)
            fd = f(math.exp(d))
    return math.exp((a + b) / 2)


def fit(classify_with_t, crops, labels):
    return golden_section(lambda T: nll_for(classify_with_t, crops, labels, T), 0.25, 8.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("crop_dir")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    import dataclasses
    from meter_ocr.classify import make_classifier
    from meter_ocr.config import load_config
    cfg = load_config(a.config)
    crops, labels = load_crops(a.crop_dir)
    if len(crops) == 0:
        print("no crops found", file=sys.stderr)
        return 1

    def classify_with_t(x, T):
        return make_classifier(dataclasses.replace(cfg, temperature=T)).classify(x)

    T = fit(classify_with_t, crops, labels)
    print(f"temperature {T:.4f}  (n={len(labels)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
