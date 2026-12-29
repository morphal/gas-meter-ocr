"""Stage 3: warp to the canvas, pick the channel, CLAHE, binarise, glare mask."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# [tunable] adaptive threshold block size and constant
BIN_BLOCK = 31
BIN_C = 10


@dataclass
class Rectified:
    gray: np.ndarray        # uint8 [112,352], CLAHE
    binary: np.ndarray      # uint8, ink = 255
    glare_mask: np.ndarray  # bool
    H: np.ndarray | None = None
    pre: np.ndarray | None = None  # channel before CLAHE (for validation)


def make_canvas(chan, cfg, H=None) -> Rectified:
    """chan: uint8 single-channel canvas (before CLAHE)."""
    med = float(np.median(chan))
    glare = (chan > cfg.glare_level) | (chan.astype(np.float32) > cfg.glare_rel * med)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))  # (columns, rows)
    gray = clahe.apply(chan)
    # geometry binary only: saturated regions have straight edges that would read as ink
    gm = cv2.dilate(glare.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    src = gray
    if gm.any() and (~glare).any():
        src = gray.copy()
        src[gm] = int(np.median(gray[~glare]))
    binary = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, BIN_BLOCK, BIN_C)
    binary = cv2.medianBlur(binary, 3)
    return Rectified(gray, binary, glare, H, chan)


def rectify(work_bgr, corners, cfg, cal):
    from .locate import validate_quad
    W, Hc = cfg.canvas_size
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, Hc - 1], [0, Hc - 1]], np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    warped = cv2.warpPerspective(work_bgr, H, (W, Hc), flags=cv2.INTER_LINEAR)
    chan = warped[..., {"b": 0, "g": 1, "r": 2}[cal.channel]]
    if not validate_quad(corners, work_bgr.shape[:2], chan, cfg):
        return None
    return make_canvas(np.ascontiguousarray(chan), cfg, H)


def ring_deviation(pre, ring=3):
    """Fraction of the outer ring of the canvas deviating >20% from the canvas median."""
    med = float(np.median(pre))
    m = np.zeros(pre.shape, bool)
    m[:ring], m[-ring:], m[:, :ring], m[:, -ring:] = True, True, True, True
    dev = np.abs(pre[m].astype(np.float32) - med) > 0.2 * max(med, 1.0)
    return float(dev.mean())
