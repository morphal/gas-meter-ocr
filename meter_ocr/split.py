"""Stage 4: de-shear, grid fit, crop."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SplitResult:
    crops: np.ndarray       # float32 [N,32,20]
    glare: np.ndarray       # bool [N]
    boxes: np.ndarray       # float [N,4] x0,y0,x1,y1 in the sheared canvas
    shear_deg: float
    offset_px: float
    pitch_px: float
    y_c: float = 0.0
    offset_max_px: float = 0.0   # bound of the grid-offset search (0 = unknown)


def _shear_matrix(angle_deg, y_c):
    k = math.tan(math.radians(angle_deg))
    return np.array([[1, k, -k * y_c], [0, 1, 0]], np.float64)


def split(rect, cfg, cal) -> SplitResult:
    W, Hc = cfg.canvas_size
    N = cfg.n_digits
    x_l, x_r = cal.left * W, cal.right * W
    y_t, y_b = cal.top * Hc, cal.bottom * Hc
    Hrow = y_b - y_t
    y_c = (y_t + y_b) / 2
    p0 = cal.pitch * W

    # 1. de-shear
    r0, r1 = max(int(round(y_t - 0.05 * Hc)), 0), min(int(round(y_b + 0.05 * Hc)) + 1, Hc)
    c0, c1 = max(int(round(x_l - 0.03 * W)), 0), min(int(round(x_r + 0.03 * W)) + 1, W)
    rng = int(cfg.shear_range_deg)
    angles = sorted(range(-rng, rng + 1), key=lambda a: (abs(a), a))
    best_a, best_s = 0, -1.0
    for a in angles:
        M = _shear_matrix(a, y_c)
        wb = cv2.warpAffine(rect.binary, M, (W, Hc), flags=cv2.INTER_NEAREST, borderValue=0)
        s = float(np.var(wb[r0:r1, c0:c1].sum(axis=0, dtype=np.float64)))
        if s > best_s:
            best_a, best_s = a, s
    M = _shear_matrix(best_a, y_c)
    gray = cv2.warpAffine(rect.gray, M, (W, Hc), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    binary = cv2.warpAffine(rect.binary, M, (W, Hc), flags=cv2.INTER_NEAREST, borderValue=0)
    pre_s = None
    if getattr(rect, "pre", None) is not None:
        pre_s = cv2.warpAffine(rect.pre, M, (W, Hc), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        pre_med = float(np.median(rect.pre))
        g5, g95 = np.percentile(rect.pre, [5, 95])
        pre_con = float(g95 - g5)
        pre_p5 = float(g5)
    glare = cv2.warpAffine(rect.glare_mask.astype(np.uint8), M, (W, Hc),
                           flags=cv2.INTER_NEAREST, borderValue=0)

    # 2. grid fit
    a0, a1 = int(round(y_t)), int(round(y_t + 0.8 * Hrow))
    colink = (binary[a0:a1] > 0).sum(axis=0).astype(np.float64)
    total = colink.sum()
    cs = np.concatenate([[0.0], np.cumsum(colink)])
    dw_nom = cal.digit_width
    offmax = int(round(0.05 * W))
    cands = [(o, p0 * (0.92 + 0.01 * j)) for o in range(-offmax, offmax + 1) for j in range(17)]
    cands.sort(key=lambda t: (abs(t[0]), abs(t[1] - p0)))
    if total == 0:
        best_off, best_p = 0, p0
    else:
        offs = np.array([c[0] for c in cands], np.float64)
        ps = np.array([c[1] for c in cands], np.float64)
        g0s = (x_l + x_r) / 2 - N * ps / 2 + offs
        hws = 0.45 * (1 - dw_nom) * ps
        gap = np.zeros(len(cands))
        for i in range(N + 1):
            xb = g0s + i * ps
            lo = np.clip(np.round(xb - hws).astype(int), 0, W)
            hi = np.clip(np.round(xb + hws).astype(int) + 1, 0, W)
            hi = np.maximum(hi, lo)
            gap += cs[hi] - cs[lo]
        cost = (gap / total + 0.02 * np.abs(offs) / (0.05 * W)
                + 0.02 * np.abs(ps - p0) / (0.08 * p0))
        k = int(np.argmin(cost))
        best_off, best_p = int(offs[k]), float(ps[k])
    g0 = (x_l + x_r) / 2 - N * best_p / 2 + best_off

    # 3. crop, 4. stretch, 5. glare
    m = cfg.cell_margin
    cw, ch = cfg.crop_size
    dw = dw_nom * best_p
    pad = 60
    gpad = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crops = np.zeros((N, ch, cw), np.float32)
    glare_flags = np.zeros(N, bool)
    boxes = np.zeros((N, 4), np.float64)
    for i in range(N):
        cx = g0 + (i + 0.5) * best_p
        x0 = int(round(cx - dw * (0.5 + m)))
        x1 = int(round(cx + dw * (0.5 + m)))
        y0 = int(round(y_c - Hrow * (0.5 + m)))
        y1 = int(round(y_c + Hrow * (0.5 + m)))
        boxes[i] = (x0, y0, x1, y1)
        patch = gpad[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
        crop = cv2.resize(patch, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
        lo, hi = np.percentile(crop, [2, 98])
        if hi - lo < 40:
            lo = hi - 80
        crops[i] = np.clip((crop - lo) / (hi - lo), 0, 1)
        gx0, gx1, gy0, gy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, Hc)
        reg = glare[gy0:gy1, gx0:gx1]
        glare_flags[i] = bool(reg.size and reg.mean() > cfg.glare_fraction)
        if pre_s is not None:
            cell = pre_s[gy0:gy1, gx0:gx1]
            if (not glare_flags[i] and cell.size
                    and float(np.median(cell)) > cfg.glare_cell_rel * pre_med):
                glare_flags[i] = True  # bright cell below the saturation level
            if glare_flags[i]:
                # a bright cell whose ink is still as dark as the ink elsewhere is lit, not washed
                ix0, ix1 = max(int(round(cx - dw * 0.5)), 0), min(int(round(cx + dw * 0.5)), W)
                iy0, iy1 = max(int(round(y_t)), 0), min(int(round(y_b)), Hc)
                core = pre_s[iy0:iy1, ix0:ix1]
                if core.size and (float(np.percentile(core, 5)) - pre_p5
                                  <= cfg.glare_ink_lift * pre_con):
                    glare_flags[i] = False
    return SplitResult(crops, glare_flags, boxes, float(best_a), float(best_off),
                       float(best_p), y_c, float(offmax))
