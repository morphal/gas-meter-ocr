"""Calibration: glass colour range, reference photo, layout, channel."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np

from .config import Calibration, Config, DEFAULT_DIR
from .locate import expand_quad, find_dial, locate_contour, order_corners, quad_margin
from .normalise import normalise
from .rectify import ring_deviation

# [tunable] glass colour range
P_LO, P_HI = 1, 99       # robust percentiles of the glass background sample
L_PAD_LO = 0.05          # L-ratio pad on the dark side (towards ink and the dark frame)
L_PAD = 0.12             # L-ratio pad on the bright side
AB_PAD = 10              # a/b pad on the side facing away from the dial colour
GAP_FRAC = 0.3           # a pad facing the dial colour is at most this fraction of the gap
RING_MAX = 0.30          # warn when more of the dial ring than this is inside the range
MARGIN_FIT_MAX = 0.03    # contour fit on the calibration frame, fraction of the LCD width
ASPECT_TOL = (0.84, 1.19)  # aspect_range written to config.json = measured aspect x these
RING_GUARD = 0.25        # contour_ring_max = ring deviation of the annotated quad + this
MIN_QUAD_AREA_FRAC = 0.001  # r3 F7: annotated quad area, fraction of the working image
MIN_QUAD_AREA_PX = 400      # and in working-image pixels


def _default_layout(n_digits):
    p = DEFAULT_DIR / "layout.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return d["left"], d["right"], d["top"], d["bottom"], d.get("digit_width", 0.68)
    from . import synth
    r = synth.ROW
    return r["left"], r["right"], r["top"], r["bottom"], r["digit_width"]


def _check_layout(layout, digit_width, n_digits):
    if isinstance(n_digits, bool) or not isinstance(n_digits, (int, np.integer)) or n_digits < 1:
        raise ValueError(f"n_digits must be an integer >= 1, got {n_digits!r}")
    if digit_width is not None and not (np.isfinite(digit_width) and 0 < digit_width <= 1):
        raise ValueError(f"digit_width must be in (0, 1], got {digit_width!r}")
    if layout is None:
        return
    vals = np.asarray(layout, np.float64).reshape(-1)
    if vals.size != 4 or not np.all(np.isfinite(vals)):
        raise ValueError("layout needs four finite numbers l,r,t,b")
    l, r, t_, b = (float(v) for v in vals)
    if not (0 <= l < r <= 1):
        raise ValueError(f"layout needs 0 <= left < right <= 1, got left={l}, right={r}")
    if not (0 <= t_ < b <= 1):
        raise ValueError(f"layout needs 0 <= top < bottom <= 1, got top={t_}, bottom={b}")


def _check_quad(pts, shape):
    """Reject corners that cannot be a display: non-finite, outside the image, or tiny."""
    h, w = shape[:2]
    if not np.all(np.isfinite(pts)):
        raise ValueError("corners must be finite numbers")
    if pts[:, 0].min() < 0 or pts[:, 0].max() > w or pts[:, 1].min() < 0 or pts[:, 1].max() > h:
        raise ValueError(f"corners lie outside the {w}x{h} calibration image")
    o = order_corners(pts)
    x, y = o[:, 0].astype(np.float64), o[:, 1].astype(np.float64)
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < max(MIN_QUAD_AREA_PX, MIN_QUAD_AREA_FRAC * w * h):
        raise ValueError(f"corner quadrilateral is degenerate (area {area:.0f} px)")


def calibrate(image, corners_xy, out_dir, layout=None, digit_width=None, n_digits=7,
              cfg=None) -> dict:
    cfg = cfg or Config()
    _check_layout(layout, digit_width, n_digits)
    nz = normalise(image, cfg.max_long_side)
    if nz is None:
        raise ValueError("calibration image unreadable or too small")
    pts = (np.asarray(corners_xy, np.float64).reshape(4, 2) - np.array(nz.offset_xy)) * nz.scale
    _check_quad(pts, nz.bgr.shape)
    quad = order_corners(pts)
    wq0 = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    hq0 = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    if not (hq0 > 1e-6 and np.isfinite(wq0 / hq0)):
        raise ValueError("corner quadrilateral has no height")
    dial = find_dial(nz.bgr, cfg)
    if dial is None:
        raise ValueError("no dial found in the calibration image")
    lab = dial.lab
    Ld, ad, bd = dial.lab_median

    # glass background statistics: quad shrunk 8% toward its centroid, warped to the canvas,
    # ink removed with the same local threshold the rectify stage uses (follows the gradient)
    W, Hc = cfg.canvas_size
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, Hc - 1], [0, Hc - 1]], np.float32)
    cen = quad.mean(axis=0)
    shrunk = (cen + (quad - cen) * 0.92).astype(np.float32)
    wl = cv2.warpPerspective(lab, cv2.getPerspectiveTransform(shrunk, dst), (W, Hc),
                             flags=cv2.INTER_LINEAR)
    ink = cv2.adaptiveThreshold(np.ascontiguousarray(wl[..., 0]), 255,
                                cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    bg = cv2.dilate(ink, np.ones((3, 3), np.uint8)) == 0
    ratio = wl[..., 0][bg].astype(np.float64) / float(Ld)
    da = wl[..., 1][bg].astype(np.float64) - ad
    db = wl[..., 2][bg].astype(np.float64) - bd
    sel_lab = np.stack([wl[..., i][bg] for i in range(3)], 1)

    def rng(x, pad, dial, pad_lo=None):
        """Robust range, padded; the pad on the side facing the dial value is at most
        GAP_FRAC of the gap, so the dial stays outside whenever the glass is separated."""
        lo, hi = float(np.percentile(x, P_LO)), float(np.percentile(x, P_HI))
        base_lo = pad if pad_lo is None else pad_lo
        pad_lo = min(base_lo, GAP_FRAC * (lo - dial)) if lo > dial else base_lo
        pad_hi = min(pad, GAP_FRAC * (dial - hi)) if hi < dial else pad
        return [lo - pad_lo, hi + pad_hi]

    l_ratio = rng(ratio, L_PAD, 1.0, L_PAD_LO)
    a_off, b_off = rng(da, AB_PAD, 0.0), rng(db, AB_PAD, 0.0)
    warnings = []
    if (l_ratio[0] <= 1.0 <= l_ratio[1] and a_off[0] <= 0.0 <= a_off[1]
            and b_off[0] <= 0.0 <= b_off[1]):
        raise ValueError("glass colour range contains the dial colour: the contour locator "
                         "cannot separate glass from dial on this frame")
    # dial ring: hull pixels between 0.08 and 0.5 LCD heights outside the quad
    hgt = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    full = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillConvexPoly(full, quad.astype(np.int32), 1)
    k0, k1 = 2 * int(round(0.08 * hgt)) + 1, 2 * int(round(0.5 * hgt)) + 1
    ring = ((dial.hull_mask > 0) & (cv2.dilate(full, np.ones((k0, k0), np.uint8)) == 0)
            & (cv2.dilate(full, np.ones((k1, k1), np.uint8)) > 0))
    rr = lab[..., 0][ring].astype(np.float64) / float(Ld)
    ra = lab[..., 1][ring].astype(np.float64) - ad
    rb = lab[..., 2][ring].astype(np.float64) - bd
    ring_frac = float(((rr >= l_ratio[0]) & (rr <= l_ratio[1]) & (ra >= a_off[0])
                       & (ra <= a_off[1]) & (rb >= b_off[0]) & (rb <= b_off[1])).mean()) \
        if ring.any() else 0.0
    if ring_frac > RING_MAX:
        warnings.append(f"{ring_frac:.0%} of the dial ring falls inside the glass colour range")

    # channel with the best digit-to-background contrast
    Hm = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(nz.bgr, Hm, (W, Hc), flags=cv2.INTER_LINEAR)
    best, best_c = "g", -1.0
    for name, idx in (("g", 1), ("r", 2), ("b", 0)):
        ch = np.ascontiguousarray(warped[..., idx])
        t, _ = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        hi, lo = ch[ch > t], ch[ch <= t]
        c = float(hi.mean() - lo.mean()) if hi.size and lo.size else 0.0
        if c > best_c:
            best, best_c = name, c

    glass = {"channel": best, "l_ratio": l_ratio, "a_offset": a_off, "b_offset": b_off,
             "abs_lab_median": [float(x) for x in np.median(sel_lab, axis=0)],
             "quad_margin": None, "ring_fraction": round(ring_frac, 4)}
    # where the annotated corners sit relative to the quad the contour locator finds
    tmp = Calibration(best, tuple(l_ratio), tuple(a_off), tuple(b_off), (0, 0, 0), n_digits,
                      0, 1, 0, 1, 1 / n_digits, 0.68)
    wq = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    hq = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    aspect = float(wq / hq)
    aspect_range = (round(ASPECT_TOL[0] * aspect, 2), round(ASPECT_TOL[1] * aspect, 2))
    found = locate_contour(nz.bgr, dataclasses.replace(cfg, aspect_range=aspect_range), tmp)
    fit = None
    if found is not None:
        inner = order_corners(found)
        mg = quad_margin(inner, quad)
        fit = float(np.linalg.norm(expand_quad(inner, mg) - quad, axis=1).max())
        width = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
        if max(abs(v) for v in mg) <= 0.25 and fit <= MARGIN_FIT_MAX * width:
            glass["quad_margin"] = [round(v, 4) for v in mg]
    if glass["quad_margin"] is None:
        warnings.append("the contour locator does not find the annotated glass on the "
                        "calibration frame; only the template locator will work")

    if layout is None:
        l, r, t_, b, dw = _default_layout(n_digits)
        if digit_width is not None:
            dw = digit_width
    else:
        l, r, t_, b = layout
        dw = 0.68 if digit_width is None else digit_width
    lay = {"n_digits": n_digits, "left": l, "right": r, "top": t_, "bottom": b,
           "pitch": (r - l) / n_digits, "digit_width": dw}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", nz.bgr)
    (out / "reference.png").write_bytes(buf.tobytes())
    (out / "reference.json").write_text(json.dumps(
        {"image": "reference.png", "corners": quad.tolist()}, indent=2), encoding="utf-8")
    (out / "glass.json").write_text(json.dumps(glass, indent=2), encoding="utf-8")
    (out / "layout.json").write_text(json.dumps(lay, indent=2), encoding="utf-8")
    cp = out / "config.json"
    cdata = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else Config().to_dict()
    cdata["n_digits"] = n_digits
    # properties of the calibrated meter: glass aspect and the ring level of a correct quad
    cdata["aspect_range"] = list(aspect_range)
    ring_ref = ring_deviation(np.ascontiguousarray(warped[..., {"b": 0, "g": 1, "r": 2}[best]]))
    cdata["contour_ring_max"] = round(min(1.0, ring_ref + RING_GUARD), 2)
    cp.write_text(json.dumps(cdata, indent=2), encoding="utf-8")
    return {"glass": glass, "layout": lay, "corners": quad.tolist(), "channel": best,
            "warnings": warnings, "contour_fit_px": fit,
            "aspect": aspect, "ring_ref": ring_ref}
