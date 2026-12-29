"""Stage 7: debug artifacts, overlay, dataset collection."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Evidence:
    work: np.ndarray        # working BGR frame
    quad: np.ndarray        # ordered corners in the working frame
    H: np.ndarray           # working -> canvas homography
    canvas_gray: np.ndarray  # CLAHE canvas in the kept orientation
    split: object           # SplitResult (kept orientation)
    rot180: bool
    decode: object          # DecodeResult


def _png(img) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError("png encode failed")
    return buf.tobytes()


def _overlay(ev: Evidence, cfg):
    img = ev.work.copy()
    cv2.polylines(img, [np.round(ev.quad).astype(np.int32).reshape(-1, 1, 2)], True,
                  (0, 0, 255), 2, cv2.LINE_AA)
    W, Hc = cfg.canvas_size
    k = math.tan(math.radians(ev.split.shear_deg))
    Hinv = np.linalg.inv(ev.H)
    for i, (x0, y0, x1, y1) in enumerate(ev.split.boxes):
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
        pts[:, 0] -= k * (pts[:, 1] - ev.split.y_c)         # undo the shear
        if ev.rot180:
            pts = np.array([W - 1, Hc - 1]) - pts
        pm = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        cv2.polylines(img, [np.round(pm).astype(np.int32).reshape(-1, 1, 2)], True,
                      (0, 200, 0), 1, cv2.LINE_AA)
    return img


def write_result_only(reading, debug_dir):
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    reading.artifacts = {"result": "result.json"}
    (d / "result.json").write_text(reading.to_json(indent=2), encoding="utf-8")


def write_debug(reading, debug_dir, ev: Evidence, cfg):
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "rectified.png").write_bytes(_png(ev.canvas_gray))
    names = []
    for i, crop in enumerate(ev.split.crops):
        n = f"digit_{i}.png"
        (d / n).write_bytes(_png(np.clip(crop * 255 + 0.5, 0, 255).astype(np.uint8)))
        names.append(n)
    (d / "overlay.png").write_bytes(_png(_overlay(ev, cfg)))
    reading.artifacts = {"rectified": "rectified.png", "digits": names,
                         "overlay": "overlay.png", "result": "result.json"}
    (d / "result.json").write_text(reading.to_json(indent=2), encoding="utf-8")


def collect_dataset(reading, ev: Evidence, cfg):
    """Training crops from confident results; glare cells are never collected."""
    if not cfg.dataset_dir or reading.status != "ok":
        return []
    if reading.confidence_pct < cfg.dataset_min_conf_pct:
        return []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    written = []
    for i, crop in enumerate(ev.split.crops):
        if ev.split.glare[i] or reading.digits[i].p < 0.9:
            continue
        label = "blank" if i < ev.decode.n_leading else reading.digits[i].digit
        data = _png(np.clip(crop * 255 + 0.5, 0, 255).astype(np.uint8))
        sha = hashlib.sha1(data).hexdigest()[:10]
        out = Path(cfg.dataset_dir) / label
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{stamp}_{sha}_p{i}.png"
        p.write_bytes(data)
        written.append(p)
    return written
