"""Real-frame augmentation: warp a calibrated frame, keep ground-truth corners."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class AugFrame:
    frame: np.ndarray
    corners: np.ndarray          # float32 [4,2] TL,TR,BR,BL in the augmented frame
    H: np.ndarray                # source -> augmented homography
    params: dict = field(default_factory=dict)
    glare_cells: tuple = ()
    glare_kind: str = ""          # "", "cell", "spot" or "band"


def lcd_angle_deg(corners):
    c = np.asarray(corners, np.float64).reshape(4, 2)
    return math.degrees(math.atan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0]))


_SS = 2     # glare masks are drawn at twice the canvas resolution


def _row_geometry(cal, canvas_size):
    W, Hc = canvas_size
    return dict(W=W, Hc=Hc, yc=(cal.top + cal.bottom) / 2 * Hc, rowh=(cal.bottom - cal.top) * Hc,
                pitch=cal.pitch * W, x_mid=(cal.left + cal.right) / 2 * W)


def _cell_x(g, cal, c):
    return g["x_mid"] + (c + 0.5 - cal.n_digits / 2) * g["pitch"]


def spot_mask(rng, cal, canvas_size=(352, 112)):
    """A small specular blob anywhere on the digit row (sub-cell glare).  Returns (mask, cells)."""
    g = _row_geometry(cal, canvas_size)
    ss, pitch, rowh = _SS, g["pitch"], g["rowh"]
    mask = np.zeros((g["Hc"] * ss, g["W"] * ss), np.float32)
    x = float(rng.uniform(cal.left * g["W"] - 0.3 * pitch, cal.right * g["W"] + 0.3 * pitch))
    y = float(rng.uniform(cal.top * g["Hc"] - 0.1 * rowh, cal.bottom * g["Hc"] + 0.1 * rowh))
    rx, ry = float(rng.uniform(0.15, 0.7)) * pitch, float(rng.uniform(0.08, 0.6)) * rowh
    ang = float(rng.uniform(0, 180))
    cv2.ellipse(mask, (int(x * ss), int(y * ss)), (max(1, int(rx * ss)), max(1, int(ry * ss))),
                ang, 0, 360, 1.0, -1)
    c = int(np.clip(round((x - g["x_mid"]) / pitch + cal.n_digits / 2 - 0.5), 0, cal.n_digits - 1))
    return mask, (c,)


def band_mask(rng, cal, canvas_size=(352, 112)):
    """A horizontal or diagonal streak across part of the digit row.  Returns (mask, cells)."""
    g = _row_geometry(cal, canvas_size)
    ss, pitch, rowh = _SS, g["pitch"], g["rowh"]
    mask = np.zeros((g["Hc"] * ss, g["W"] * ss), np.float32)
    n = cal.n_digits
    c0 = int(rng.integers(0, n))
    c1 = int(rng.integers(c0, n))
    v = float(rng.uniform(-0.1, 1.1))
    th = float(rng.uniform(0.06, 0.30))
    sl = float(rng.uniform(-0.3, 0.3))
    x0, x1 = _cell_x(g, cal, c0) - 0.6 * pitch, _cell_x(g, cal, c1) + 0.6 * pitch
    y0 = cal.top * g["Hc"] + v * rowh
    y1 = y0 + sl * rowh
    cv2.line(mask, (int(x0 * ss), int(y0 * ss)), (int(x1 * ss), int(y1 * ss)), 1.0,
             max(1, int(th * rowh * ss)))
    return mask, tuple(range(c0, c1 + 1))


def paint_mask(bgr, corners, mask, alpha, canvas_size=(352, 112)):
    """Blend white into the frame where a canvas-space mask (drawn at 2x) is set."""
    W, Hc = canvas_size
    ss = _SS
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    mask = np.clip(mask * 1.6, 0, 1) * alpha
    dst = np.array([[0, 0], [W * ss - 1, 0], [W * ss - 1, Hc * ss - 1], [0, Hc * ss - 1]],
                   np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    h, w = bgr.shape[:2]
    m = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    m = m[..., None]
    return np.clip(bgr.astype(np.float32) * (1 - m) + 255.0 * m, 0, 255).astype(np.uint8)


def paint_glare(bgr, corners, cal, cells, alpha, canvas_size=(352, 112)):
    """Feathered white ellipses over the listed digit cells (cell geometry from the layout)."""
    g = _row_geometry(cal, canvas_size)
    ss = _SS
    mask = np.zeros((g["Hc"] * ss, g["W"] * ss), np.float32)
    for c in cells:
        cv2.ellipse(mask, (int(round(_cell_x(g, cal, c) * ss)), int(round(g["yc"] * ss))),
                    (int(round(0.6 * g["pitch"] * ss)), int(round(0.75 * g["rowh"] * ss))),
                    0, 0, 360, 1.0, -1)
    return paint_mask(bgr, corners, mask, alpha, canvas_size)


def warp_frame(bgr, corners, *, rot_deg=0.0, scale=1.0, tilt_x_deg=0.0, tilt_y_deg=0.0,
               border=cv2.BORDER_REFLECT_101):
    h, w = bgr.shape[:2]
    ow, oh = int(round(w * scale)), int(round(h * scale))
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    P = np.zeros((4, 3), np.float64)
    P[:, :2] = (src - np.array([w / 2, h / 2])) * scale
    a, b, c = map(math.radians, (rot_deg, tilt_y_deg, tilt_x_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    Q = P @ (Rz @ Ry @ Rx).T
    f = 1.25 * max(ow, oh)
    dst = np.stack([f * Q[:, 0] / (f + Q[:, 2]), f * Q[:, 1] / (f + Q[:, 2])], 1)
    dst = (dst + np.array([ow / 2, oh / 2])).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(bgr, H, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border)
    gt = cv2.perspectiveTransform(np.asarray(corners, np.float32).reshape(-1, 1, 2), H)
    return out, gt.reshape(4, 2).astype(np.float32), H


def augment(bgr, corners, cal, rng, *, rot_abs=25.0, scale=(0.6, 1.4), tilt=20.0, blur=1.5,
            brightness=(0.7, 1.3), cast=0.10, noise=1.0, glare_prob=0.35, glare_alpha=(0.2, 1.0),
            border=cv2.BORDER_REFLECT_101, margin_px=8, min_width_px=150, max_tries=20,
            glare_kinds=("cell",)):
    """One random augmentation of a calibrated frame (bgr = normalised working image).

    glare_kinds: which glare painters a glared frame draws from, uniformly: "cell" (whole-cell
    ellipses, the default and the only one that draws no extra random numbers), "spot"
    (sub-cell blob) and "band" (streak across part of the row)."""
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    base = lcd_angle_deg(corners)
    for _ in range(max_tries):
        p = dict(rot_deg=float(rng.uniform(-rot_abs, rot_abs)) - base,
                 scale=float(rng.uniform(*scale)),
                 tilt_x_deg=float(rng.uniform(-tilt, tilt)),
                 tilt_y_deg=float(rng.uniform(-tilt, tilt)))
        blur_s = float(rng.uniform(0, blur))
        gain = float(rng.uniform(*brightness))
        gb, gr = float(rng.uniform(1 - cast, 1 + cast)), float(rng.uniform(1 - cast, 1 + cast))
        cells, alpha, kind, mask = (), 0.0, "", None
        if rng.random() < glare_prob:
            kind = glare_kinds[0] if len(glare_kinds) == 1 else glare_kinds[int(rng.integers(
                0, len(glare_kinds)))]
            if kind == "spot":
                mask, cells = spot_mask(rng, cal)
            elif kind == "band":
                mask, cells = band_mask(rng, cal)
            else:
                k = int(rng.integers(1, 4))
                start = 0 if rng.random() < 0.5 else int(rng.integers(0, cal.n_digits - k + 1))
                cells = tuple(range(start, start + k))
            alpha = float(rng.uniform(*glare_alpha))
        if mask is not None:
            src = paint_mask(bgr, corners, mask, alpha)
        else:
            src = paint_glare(bgr, corners, cal, cells, alpha) if cells else bgr
        out, gt, H = warp_frame(src, corners, border=border, **p)
        oh, ow = out.shape[:2]
        wid = (np.linalg.norm(gt[1] - gt[0]) + np.linalg.norm(gt[2] - gt[3])) / 2
        if (gt[:, 0].min() < margin_px or gt[:, 0].max() > ow - 1 - margin_px
                or gt[:, 1].min() < margin_px or gt[:, 1].max() > oh - 1 - margin_px
                or wid < min_width_px):
            continue
        img = out.astype(np.float32) * (gain * np.array([gb, 1.0, gr], np.float32))
        img = np.clip(img, 0, 255)
        if blur_s > 0.1:
            img = cv2.GaussianBlur(img, (0, 0), blur_s)
        if noise > 0:
            img = img + rng.normal(0, noise, img.shape).astype(np.float32)
        frame = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        p.update(blur=blur_s, brightness=gain, gain_b=gb, gain_r=gr, glare_alpha=alpha)
        return AugFrame(frame, gt, H, p, cells, kind)
    raise RuntimeError("could not place the LCD inside the frame")
