"""Synthetic dial / frame renderer (used for every test: no real frames exist)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .segments import SEG_BOXES, PATTERNS

# [tunable] colours (BGR)
DIAL_FILL = (225, 225, 225)
GLASS = (120, 150, 135)
INK = (40, 50, 45)
STRAP = (25, 25, 25)

DIAL_W, DIAL_H = 600, 440
GLASS_X0, GLASS_X1, GLASS_Y0, GLASS_Y1 = 150, 450, 150, 257
GW, GH = GLASS_X1 - GLASS_X0, GLASS_Y1 - GLASS_Y0
STRAP_X0, STRAP_X1, STRAP_Y0, STRAP_Y1 = 110, 490, 257, 330

ROW = dict(left=0.06, right=0.80, top=0.22, bottom=0.78, digit_width=0.68)
ROW["pitch"] = (ROW["right"] - ROW["left"]) / 7
N_DIGITS = 7


def _pt(x, y, ss):
    return (int(round(x * ss)), int(round(y * ss)))


def _draw_glass_content(img, ox, oy, ss, text, slant_deg, glare_cells, washout, fill=True):
    """Draw glass rectangle + digits at (ox, oy) (1x units) on an ss-scaled image."""
    if len(text) != N_DIGITS or any(c not in PATTERNS for c in text):
        raise ValueError(f"text must be {N_DIGITS} chars from {sorted(PATTERNS)}")
    x0, y0 = ox, oy
    if fill:
        cv2.rectangle(img, _pt(x0, y0, ss), _pt(x0 + GW, y0 + GH, ss), GLASS, -1)
    left = ROW["left"] * GW
    top, bottom = ROW["top"] * GH, ROW["bottom"] * GH
    pitch = ROW["pitch"] * GW
    dw = ROW["digit_width"] * pitch
    rowh = bottom - top
    yc = top + rowh / 2
    t = math.tan(math.radians(slant_deg))
    inset = 0.012

    def sh(x, y):  # glass-local 1x coords -> image coords (shear about row centre)
        return (x0 + x + t * (yc - y), y0 + y)

    for i, ch in enumerate(text):
        cx = left + (i + 0.5) * pitch
        bx0, by0 = cx - dw / 2, top
        for s in PATTERNS[ch]:
            u0, u1, v0, v1 = SEG_BOXES[s]
            u0, u1, v0, v1 = u0 + inset, u1 - inset, v0 + inset, v1 - inset
            xs0, xs1 = bx0 + u0 * dw, bx0 + u1 * dw
            ys0, ys1 = by0 + v0 * rowh, by0 + v1 * rowh
            poly = np.array([_pt(*sh(xs0, ys0), ss), _pt(*sh(xs1, ys0), ss),
                             _pt(*sh(xs1, ys1), ss), _pt(*sh(xs0, ys1), ss)], np.int32)
            cv2.fillConvexPoly(img, poly, INK)
    # decimal point between digits 4 and 5, then the unit label
    dpx = left + 4 * pitch
    dpy = (ROW["bottom"] - 0.035) * GH
    cv2.circle(img, _pt(x0 + dpx, y0 + dpy, ss), int(round(0.0085 * GW * ss)), INK, -1)
    cv2.putText(img, "m3", _pt(x0 + 0.855 * GW, y0 + 0.62 * GH, ss),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42 * ss, INK, max(1, ss), cv2.LINE_AA)
    # glare: opaque white ellipses over the listed cells
    if glare_cells:
        mask = np.zeros(img.shape[:2], np.float32)
        for c in glare_cells:
            cx = left + (c + 0.5) * pitch
            cv2.ellipse(mask, _pt(x0 + cx, y0 + yc, ss),
                        (int(round(0.6 * pitch * ss)), int(round(0.75 * rowh * ss))),
                        0, 0, 360, 1.0, -1)
        k = int(3 * ss) | 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        mask = np.clip(mask * 1.6, 0, 1)  # alpha 1 inside, the feather only softens the rim
        m = mask[..., None]
        img[:] = np.clip(img.astype(np.float32) * (1 - m) + 255 * m, 0, 255).astype(np.uint8)
    if washout > 0:
        a, b = _pt(x0, y0, ss), _pt(x0 + GW, y0 + GH, ss)
        reg = img[a[1]:b[1], a[0]:b[0]].astype(np.float32)
        img[a[1]:b[1], a[0]:b[0]] = ((1 - washout) * reg + washout * 255).astype(np.uint8)


def _print_content(img, ss):
    """Printed dial content (ORB features), all outside the glass and strap."""
    S = ss
    blk, red = (20, 20, 20), (20, 20, 150)

    def txt(s, x, y, scale, th, col=blk, font=cv2.FONT_HERSHEY_SIMPLEX):
        cv2.putText(img, s, _pt(x, y, S), font, scale * S, col, max(1, th * S), cv2.LINE_AA)

    txt("GRAND 6", 40, 85, 1.6, 3)
    txt("G4  Qmax 6 m3/h", 330, 40, 0.6, 1, red, cv2.FONT_HERSHEY_DUPLEX)
    txt("Qmin 0.04 m3/h", 330, 78, 0.6, 1, red, cv2.FONT_HERSHEY_COMPLEX)
    txt("Pmax 5 kPa", 330, 115, 0.65, 1, blk, cv2.FONT_HERSHEY_TRIPLEX)
    txt("No 04711862", 40, 385, 0.85, 2)
    txt("2026", 330, 392, 1.1, 2, red, cv2.FONT_HERSHEY_DUPLEX)
    txt("GOST 28724-90", 40, 425, 0.6, 1, blk, cv2.FONT_HERSHEY_COMPLEX)
    txt("TYPE SGK-G4 IP54", 280, 428, 0.55, 1, blk, cv2.FONT_HERSHEY_SIMPLEX)
    txt("-20..+50 C", 470, 345, 0.5, 1, red, cv2.FONT_HERSHEY_PLAIN)
    rng = np.random.default_rng(1234)  # fixed: the printed dial is one physical object
    for (px, py) in ((25, 160), (505, 150)):
        cells = rng.random((10, 10)) < 0.5
        for r in range(10):
            for c in range(10):
                if cells[r, c]:
                    cv2.rectangle(img, _pt(px + 8 * c, py + 8 * r, S),
                                  _pt(px + 8 * c + 8, py + 8 * r + 8, S), (30, 30, 30), -1)
    cv2.circle(img, _pt(545, 70, S), 30 * S, (60, 40, 20), -1)
    cv2.circle(img, _pt(545, 70, S), 17 * S, DIAL_FILL, -1)
    cv2.circle(img, _pt(545, 70, S), 7 * S, (30, 30, 160), -1)
    tri = np.array([_pt(60, 335, S), _pt(100, 335, S), _pt(80, 300, S)], np.int32)
    cv2.fillConvexPoly(img, tri, (40, 40, 160))
    poly = np.array([_pt(515, 285, S), _pt(570, 270, S), _pt(580, 320, S), _pt(525, 330, S)],
                    np.int32)
    cv2.fillConvexPoly(img, poly, (70, 50, 30))
    cv2.rectangle(img, _pt(20, 255, S), _pt(95, 275, S), blk, 2 * S)


def render_dial(text, *, slant_deg=8.0, seed=0, glare_cells=(), washout=0.0):
    ss = 3
    img = np.empty((DIAL_H * ss, DIAL_W * ss, 3), np.uint8)
    img[:] = DIAL_FILL
    _print_content(img, ss)
    _draw_glass_content(img, GLASS_X0, GLASS_Y0, ss, text, slant_deg, glare_cells, washout)
    cv2.rectangle(img, _pt(STRAP_X0, STRAP_Y0, ss), _pt(STRAP_X1, STRAP_Y1, ss), STRAP, -1)
    dial = cv2.resize(img, (DIAL_W, DIAL_H), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(seed)
    dial = np.clip(dial.astype(np.float32) + rng.normal(0, 1.0, dial.shape[:2])[..., None],
                   0, 255).astype(np.uint8)
    corners = np.array([[GLASS_X0, GLASS_Y0], [GLASS_X1, GLASS_Y0],
                        [GLASS_X1, GLASS_Y1], [GLASS_X0, GLASS_Y1]], np.float32)
    return dial, corners


def render_lcd_canvas(text, size=(352, 112), slant_deg=8.0, noise=2.0, seed=0):
    """Glass only, at canvas resolution, as a single (green) channel."""
    ss = 3
    img = np.empty((GH * ss, GW * ss, 3), np.uint8)
    img[:] = GLASS
    _draw_glass_content(img, 0, 0, ss, text, slant_deg, (), 0.0, fill=False)
    img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    g = img[..., 1].astype(np.float32)
    if noise > 0:
        g += np.random.default_rng(seed).normal(0, noise, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


@dataclass
class Frame:
    frame: np.ndarray
    corners: np.ndarray
    H: np.ndarray
    text: str


def place_in_frame(dial, lcd_corners, *, frame_size=(960, 720), rot_deg=0, scale=1.0,
                   tilt_x_deg=0, tilt_y_deg=0, shift=(0, 0), blur_sigma=0, brightness=1.0,
                   blue_cast=False, noise_sigma=2.0, seed=0):
    rng = np.random.default_rng(seed)
    fw, fh = frame_size
    h, w = dial.shape[:2]
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    grad = 15.0 * (0.6 * (xx / fw * 2 - 1) + 0.4 * (yy / fh * 2 - 1))
    blot = cv2.GaussianBlur(rng.normal(0, 6.0, (fh, fw)).astype(np.float32), (0, 0), 6)
    wall = np.empty((fh, fw, 3), np.float32)
    wall[..., 0], wall[..., 1], wall[..., 2] = 95 + grad + blot, 100 + grad + blot, 105 + grad + blot
    wall = np.clip(wall, 0, 255).astype(np.uint8)

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    cen = np.array([w / 2, h / 2], np.float32)
    P = np.zeros((4, 3), np.float64)
    P[:, :2] = (src - cen) * scale
    a, b, c = map(math.radians, (rot_deg, tilt_y_deg, tilt_x_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    Q = P @ (Rz @ Ry @ Rx).T
    f = 1200.0
    dst = np.stack([f * Q[:, 0] / (f + Q[:, 2]), f * Q[:, 1] / (f + Q[:, 2])], 1)
    dst = (dst + np.array([fw / 2, fh / 2]) + np.array(shift, np.float64)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = wall.copy()
    cv2.warpPerspective(dial, H, (fw, fh), dst=out, flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_TRANSPARENT)
    out = out.astype(np.float32)
    if blue_cast:
        out *= np.array([1.18, 1.0, 0.85], np.float32)
    out *= brightness
    out = np.clip(out, 0, 255)
    if blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
    if noise_sigma > 0:
        out = out + rng.normal(0, noise_sigma, out.shape).astype(np.float32)
    frame = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    corners = cv2.perspectiveTransform(
        np.asarray(lcd_corners, np.float32).reshape(-1, 1, 2), H).reshape(4, 2)
    return frame, corners.astype(np.float32), H


def render_frame(text, *, slant_deg=8.0, glare_cells=(), washout=0.0, seed=0, **kw):
    dial, lcd = render_dial(text, slant_deg=slant_deg, seed=seed, glare_cells=glare_cells,
                            washout=washout)
    frame, corners, H = place_in_frame(dial, lcd, seed=seed, **kw)
    return Frame(frame, corners, H, text)


def text_for_value(value, n=7, decimals=3):
    from decimal import Decimal, ROUND_HALF_UP
    v = int((Decimal(str(value)) * 10 ** decimals).to_integral_value(ROUND_HALF_UP))
    if not 0 <= v < 10 ** n:
        raise ValueError("value out of display range")
    return f"{v:0{n}d}"
