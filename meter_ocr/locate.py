"""Stage 2: find the LCD quadrilateral (contour and template locators), order, validate."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


# [tunable] contour locator
DIAL_MERGE_FRAC = 0.25   # bright blobs at least this fraction of the largest belong to the dial
GLASS_MIN_SOLIDITY = 0.70  # component area / convex hull area
GLASS_MIN_QUAD_FILL = 0.85  # convex hull area / fitted quad area
GLASS_MAX_CANDIDATES = 6


# --------------------------------------------------------------------------- helpers
def _percentile_u8(arr, q):
    h = np.bincount(arr.ravel(), minlength=256).cumsum()
    return int(np.searchsorted(h, q / 100.0 * h[-1]))


def _odd(x):
    k = int(round(x))
    return k if k % 2 == 1 else k + 1


def order_corners(pts):
    """Return the 4 points as TL, TR, BR, BL (valid for rotations within +-90 deg)."""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang, kind="stable")]
    best, best_score = None, None
    for r in range(4):
        q = np.roll(p, -r, axis=0)
        e01 = np.linalg.norm(q[1] - q[0])
        e12 = np.linalg.norm(q[2] - q[1])
        if e01 >= e12 and (q[1][0] - q[0][0]) > 0:
            return q.astype(np.float32)
        s = q[1][0] - q[0][0]
        if best is None or s > best_score:
            best, best_score = q, s
    return best.astype(np.float32)


def validate_quad(corners, work_shape, canvas_pre_clahe, cfg) -> bool:
    c = np.asarray(corners, np.float32).reshape(4, 2)
    if not np.all(np.isfinite(c)):
        return False
    if not cv2.isContourConvex(c.reshape(4, 1, 2)):
        return False
    h, w = work_shape[:2]
    m = cfg.border_margin_px
    if (c[:, 0].min() < m or c[:, 0].max() > w - 1 - m
            or c[:, 1].min() < m or c[:, 1].max() > h - 1 - m):
        return False
    tl, tr, br, bl = c
    width = (np.linalg.norm(tl - tr) + np.linalg.norm(bl - br)) / 2
    height = (np.linalg.norm(tl - bl) + np.linalg.norm(tr - br)) / 2
    if width < cfg.min_lcd_width_px or height <= 0:
        return False
    aspect = width / height
    if not (cfg.aspect_range[0] <= aspect <= cfg.aspect_range[1]):
        return False
    if canvas_pre_clahe is not None:
        p5, p95 = np.percentile(canvas_pre_clahe, [5, 95])
        if p95 - p5 < cfg.min_contrast:
            return False
    return True


# --------------------------------------------------------------------------- dial
@dataclass
class Dial:
    hull_mask: np.ndarray  # uint8 filled convex hull
    lab_median: np.ndarray  # float [3]
    area: float
    lab: np.ndarray        # full-frame 8-bit Lab


def find_dial(bgr, cfg):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V, S = hsv[..., 2], hsv[..., 1]
    thr = cfg.dial_v_frac * _percentile_u8(V, 98)
    bright = ((V >= thr) & (S <= cfg.dial_s_max)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 0.05 * bgr.shape[0] * bgr.shape[1]:
        return None
    # the strap can split the dial into two blobs: keep every blob of comparable size
    amax = stats[k, cv2.CC_STAT_AREA]
    keep = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= DIAL_MERGE_FRAC * amax]
    comp = np.isin(labels, keep).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = np.concatenate(cnts)
    hull = cv2.convexHull(pts)
    hull_mask = np.zeros_like(comp)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    med = np.median(lab[comp > 0][::5], axis=0)
    return Dial(hull_mask, med, float(hull_mask.sum()), lab)


# --------------------------------------------------------------------------- contour locator
def _quad_from_hull(hull):
    per = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _refine(quad, dense):
    """Fit a line to each glass edge and intersect neighbours; keep the quad on failure."""
    q = quad.astype(np.float64)
    short = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]),
                np.linalg.norm(q[3] - q[2]), np.linalg.norm(q[0] - q[3]))
    width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    dense = dense.astype(np.float64)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        rel = dense - a
        t = rel @ u
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        sel = (dist < 0.03 * short) & (t > 0.1 * L) & (t < 0.9 * L)
        if sel.sum() >= 8:
            vx, vy, x0, y0 = cv2.fitLine(dense[sel].astype(np.float32), cv2.DIST_HUBER,
                                         0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
        else:
            lines.append((a, u))
    out = np.zeros((4, 2))
    for i in range(4):
        p1, d1 = lines[(i - 1) % 4]
        p2, d2 = lines[i]
        A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
        if abs(np.linalg.det(A)) < 1e-9:
            return quad
        s = np.linalg.solve(A, p2 - p1)
        out[i] = p1 + s[0] * d1
    if np.any(np.linalg.norm(out - q, axis=1) > 0.08 * width):
        return quad
    return out.astype(np.float32)


def locate_contour(bgr, cfg, cal, refine=True):
    dial = find_dial(bgr, cfg)
    if dial is None:
        return None
    lab = dial.lab
    Ld, ad, bd = dial.lab_median
    L = lab[..., 0].astype(np.float32)
    A = lab[..., 1].astype(np.float32) - ad
    B = lab[..., 2].astype(np.float32) - bd
    ratio = L / max(float(Ld), 1.0)
    in_range = ((ratio >= cal.l_ratio[0]) & (ratio <= cal.l_ratio[1])
                & (A >= cal.a_offset[0]) & (A <= cal.a_offset[1])
                & (B >= cal.b_offset[0]) & (B <= cal.b_offset[1]))
    root = math.sqrt(dial.area)
    er = max(3, int(round(0.015 * root)))
    inner = cv2.erode(dial.hull_mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
    mask = (in_range & (inner > 0)).astype(np.uint8)
    # No closing: the glass is bounded by a thin dark frame, and closing would bridge it to
    # dial regions of the same colour.  Digits are holes or bays; the convex hull covers them.
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:GLASS_MAX_CANDIDATES]
    big = quad = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.01 * dial.area:
            break
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        q = order_corners(_quad_from_hull(hull))
        w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        if h <= 0 or not (cfg.aspect_range[0] <= w / h <= cfg.aspect_range[1]):
            continue
        if (area < GLASS_MIN_SOLIDITY * hull_area
                or hull_area < GLASS_MIN_QUAD_FILL * cv2.contourArea(q.reshape(4, 1, 2))):
            continue
        big, quad = c, q
        break
    if quad is None:
        return None
    if refine:
        quad = _refine(quad, big.reshape(-1, 2))
    mg = getattr(cal, "quad_margin", None)
    if mg is not None and any(mg):
        quad = expand_quad(order_corners(quad), mg)
    return quad


def expand_quad(quad, margin):
    """Grow an ordered quad by (left, top, right, bottom) fractions of its own unit square."""
    l, t, r, b = margin
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(unit, np.asarray(quad, np.float32))
    pts = np.array([[-l, -t], [1 + r, -t], [1 + r, 1 + b], [-l, 1 + b]], np.float32)
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(4, 2).astype(np.float32)


def quad_margin(inner, outer):
    """Margins such that expand_quad(inner, m) ~ outer (both ordered TL,TR,BR,BL)."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(inner, np.float32), unit)
    uv = cv2.perspectiveTransform(np.asarray(outer, np.float32).reshape(-1, 1, 2), H).reshape(4, 2)
    return (float(-(uv[0, 0] + uv[3, 0]) / 2), float(-(uv[0, 1] + uv[1, 1]) / 2),
            float((uv[1, 0] + uv[2, 0]) / 2 - 1), float((uv[2, 1] + uv[3, 1]) / 2 - 1))


# --------------------------------------------------------------------------- template locator
@dataclass
class Template:
    pts: np.ndarray         # reference keypoint coordinates [n,2]
    des: np.ndarray
    corners: np.ndarray     # reference LCD corners [4,2]


def _orb(cfg):
    return cv2.ORB_create(nfeatures=cfg.orb_features)


def build_template(cfg, cal):
    if cal.reference_path is None or not cal.reference_path.exists() or not cal.reference_corners:
        return None
    ref = cv2.imdecode(np.fromfile(str(cal.reference_path), np.uint8), cv2.IMREAD_GRAYSCALE)
    kp, des = _orb(cfg).detectAndCompute(ref, None)
    if des is None or len(kp) < 4:
        return None
    pts = np.array([k.pt for k in kp], np.float32)
    return Template(pts, des, np.asarray(cal.reference_corners, np.float32))


class TemplateLocator:
    def __init__(self, cfg, template):
        self.cfg, self.template = cfg, template
        self.orb = _orb(cfg)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def __call__(self, bgr):
        """Returns (corners float32[4,2], inliers) or None."""
        t, cfg = self.template, self.cfg
        if t is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 4:
            return None
        pairs = self.matcher.knnMatch(t.des, des, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2)
                if m.distance < cfg.ratio_test * n.distance]
        if len(good) < 15:
            return None
        src = t.pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst = np.array([kp[m.trainIdx].pt for m in good], np.float32).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_reproj_px)
        if H is None:
            return None
        n_in = int(inl.sum())
        if n_in < cfg.min_inliers:
            return None
        out = cv2.perspectiveTransform(t.corners.reshape(-1, 1, 2), H).reshape(4, 2)
        return out.astype(np.float32), n_in


def locate_template(bgr, cfg, template):
    return TemplateLocator(cfg, template)(bgr)
