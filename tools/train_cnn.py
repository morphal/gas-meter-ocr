"""Train classifier B (small CNN) on collected crops and export an int8 ONNX model.

Requires `pip install torch`; torch is NOT part of the runtime environment, and this script
has not been run in the development environment.

Usage:  python tools/train_cnn.py <dataset_dir> --out model.onnx [--epochs 30]

<dataset_dir>/<label>/*.png, labels being the 12 class names (0..9, blank, other).
Net: conv3x3 16, 32, 32 (ReLU; MaxPool 2 after the first two), global average pool,
dense 12 = 14,444 parameters.  Writes <out> (int8) and <out>.json with the temperature
fitted on a 15% hold-out.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def augment(img, rng):
    """img float32 [32,20] in [0,1] (bright background). Spec augmentation set."""
    import cv2
    h, w = img.shape
    ang = rng.uniform(-5, 5)
    shear = np.tan(np.radians(rng.uniform(-8, 8)))
    sc = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-2, 2, 2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[0, 1] += shear
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    out = (out - 0.5) * rng.uniform(0.7, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)
    if rng.random() < 0.2:  # glare patch
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        yy, xx = np.mgrid[0:h, 0:w]
        m = np.exp(-(((xx - cx) / rng.uniform(3, 8)) ** 2 + ((yy - cy) / rng.uniform(5, 12)) ** 2))
        out = out + m * rng.uniform(0.3, 1.0)
    return np.clip(out, 0, 1).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("train_cnn.py requires `pip install torch`; not part of the runtime environment",
              file=sys.stderr)
        return 1
    import cv2
    from meter_ocr.types import CLASS_NAMES
    from fit_temperature import golden_section

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    xs, ys = [], []
    for k, name in enumerate(CLASS_NAMES):
        for p in sorted((Path(a.dataset_dir) / name).glob("*.png")):
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.shape == (32, 20):
                xs.append(img.astype(np.float32) / 255.0)
                ys.append(k)
    if not xs:
        print("no training crops found", file=sys.stderr)
        return 1
    X, Y = np.stack(xs), np.array(ys)
    idx = rng.permutation(len(X))
    n_val = max(1, int(0.15 * len(X)))
    va, tr = idx[:n_val], idx[n_val:]

    net = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 12))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    lossf = nn.CrossEntropyLoss()
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), a.batch):
            b = order[i:i + a.batch]
            xb = np.stack([augment(X[j], rng) for j in b])[:, None]
            loss = lossf(net(torch.from_numpy(xb)), torch.from_numpy(Y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    out = Path(a.out)
    fp32 = out.with_name(out.stem + "_fp32.onnx")
    torch.onnx.export(net, torch.zeros(1, 1, 32, 20), str(fp32), opset_version=17,
                      input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}})

    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": X[j][None, None]} for j in tr[:200]])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(fp32), str(out), Reader(), weight_type=QuantType.QInt8,
                    activation_type=QuantType.QInt8)

    # temperature on the hold-out, using the exported int8 model
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out))
    logits = sess.run(None, {"x": X[va][:, None]})[0].astype(np.float64)

    def nll(T):
        z = logits / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(-lp[np.arange(len(va)), Y[va]].mean())

    T = golden_section(nll, 0.25, 8.0)
    Path(str(out) + ".json").write_text(json.dumps({"temperature": T}), encoding="utf-8")
    print(f"wrote {out}  temperature {T:.3f}  holdout n={len(va)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
