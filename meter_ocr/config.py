"""Configuration and calibration loading (JSON only)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent / "calibration"


@dataclass
class Config:
    n_digits: int = 7
    decimals: int = 3
    qmax_m3h: float = 6.0
    rate_safety: float = 1.2
    default_max_delta_m3: float = 10.0
    conf_accept: float = 0.90
    pinned_floor: float = 0.02
    free_floor: float = 0.30
    temperature: float = 1.0
    canvas_size: tuple = (352, 112)
    aspect_range: tuple = (2.3, 3.3)
    min_lcd_width_px: int = 150
    min_inliers: int = 15
    allow_180: bool = False
    shear_range_deg: int = 15
    crop_size: tuple = (20, 32)
    cell_margin: float = 0.20
    glare_level: int = 250
    glare_fraction: float = 0.25
    glare_rel: float = 1.35          # [tunable] pixel > glare_rel * canvas median is glare
    cache_ring_max: float = 0.08     # [tunable] max outer-ring increase (vs fill) for cached corners
    cache_shear_tol: float = 2.0     # [tunable] degrees
    cache_offset_tol: float = 2.0    # [tunable] px
    cache_pitch_tol: float = 0.0151  # [tunable] fraction of pitch
    contour_ring_max: float = 0.4    # [tunable] contour quad rejected above this ring deviation
    glare_cell_rel: float = 1.05     # [tunable] cell median > rel * canvas median => glare
    glare_ink_lift: float = 0.25     # [tunable] flagged cell unflagged when its ink p5 lift <= this x canvas contrast
    glare_neighbour_p: float = 0.95  # [tunable] cap at low_confidence when an unflagged, unpinned cell next to a glare cell has top-class p below this (0 = off)
    strict_glare_pin: bool = True   # policy: cap at low_confidence when a glare-flagged cell is pinned by the narrow range only, or by the reference alone when no age was given
    locator_disagree: float = 0.03   # [tunable] an ok contour read gives way to the template locator when their quads differ by more than this fraction of the LCD width (0 = off)
    glare_pin_min_q: float = 0.8     # [tunable] with strict_glare_pin and no reference_age: a glare-flagged pinned cell keeps ok only when the image still gives its pinned digit q >= this (0 = off, >1 = always cap)
    free_min_p: float = 0.8          # [tunable] with a reference: cap at low_confidence when a free (unpinned) cell's chosen digit has p below this (0 = off)
    pinned_min_q_noage: float = 0.3  # [tunable] with a reference but no reference_age: cap at low_confidence when an unglared pinned cell's pinned digit has q below this (0 = off)
    pinned_contrary: bool = True     # [tunable] fail the evidence guard when an unglared pinned cell has another digit with q >= free_floor
    # added parameters
    max_long_side: int = 960
    min_contrast: float = 40
    prob_floor: float = 1e-4
    classifier: str = "segment"
    cnn_model_path: str | None = None
    seg_beta: float = 12.0
    seg_other_distance: float = 0.8
    seg_lo: float = 0.15
    seg_hi: float = 0.65
    locators: tuple = ("contour", "template", "cached")
    border_margin_px: int = 3
    dial_v_frac: float = 0.70
    dial_s_max: int = 90
    orb_features: int = 1500
    ratio_test: float = 0.75
    ransac_reproj_px: float = 4.0
    rollover: bool = False
    dataset_dir: str | None = None
    dataset_min_conf_pct: float = 99.0
    calibration_dir: str | None = None
    # runtime only, set by load_config (directory of the config file)
    _config_dir: str | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_config_dir", None)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


_TUPLES = {"canvas_size", "aspect_range", "crop_size", "locators"}
MIN_CANVAS = (64, 24)    # smallest canvas / crop (w, h) the geometry stages can work with
MIN_CROP = (8, 12)
SEGMENT_CROP, SEGMENT_MARGIN = (20, 32), 0.20   # geometry classify.SLICES is written for


def validate_config(cfg: Config) -> None:
    """Reject values that would make OpenCV fail deep inside the pipeline, and numbers that
    silently disable a guard (NaN compares false with everything)."""
    for f in fields(cfg):
        if f.name.startswith("_"):
            continue
        v = getattr(cfg, f.name)
        for x in (v if isinstance(v, (tuple, list)) else (v,)):
            if isinstance(x, float) and not math.isfinite(x):
                raise ValueError(f"config key {f.name!r} must be finite, got {x!r}")
    if not 0 < cfg.prob_floor < 1:
        raise ValueError(f"config key 'prob_floor' must be in (0, 1), got {cfg.prob_floor!r}")
    if not cfg.temperature > 0:
        raise ValueError(f"config key 'temperature' must be > 0, got {cfg.temperature!r}")
    if not 0 <= cfg.decimals < cfg.n_digits:
        raise ValueError(f"config key 'decimals' must satisfy 0 <= decimals < n_digits "
                         f"({cfg.n_digits}), got {cfg.decimals!r}")
    if not cfg.seg_lo < cfg.seg_hi:
        raise ValueError(f"config key 'seg_lo' ({cfg.seg_lo!r}) must be below 'seg_hi' "
                         f"({cfg.seg_hi!r})")
    for name in ("conf_accept", "pinned_floor", "free_floor", "free_min_p",
                 "pinned_min_q_noage", "glare_neighbour_p"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"config key {name!r} must be in [0, 1], got {getattr(cfg, name)!r}")
    # (glare_pin_min_q is documented as "> 1 = always cap", so it only needs to be >= 0)
    if cfg.glare_pin_min_q < 0:
        raise ValueError(f"config key 'glare_pin_min_q' must be >= 0, got {cfg.glare_pin_min_q!r}")
    if not cfg.default_max_delta_m3 > 0:
        raise ValueError(f"config key 'default_max_delta_m3' must be > 0, "
                         f"got {cfg.default_max_delta_m3!r}")
    if not 0 <= cfg.cell_margin < 0.5:   # every classifier crops its cells with this margin
        raise ValueError(f"config key 'cell_margin' must be in [0, 0.5), got {cfg.cell_margin!r}")
    for name, low in (("canvas_size", MIN_CANVAS), ("crop_size", MIN_CROP)):
        v = getattr(cfg, name)
        if (len(v) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in v)
                or v[0] < low[0] or v[1] < low[1]):
            raise ValueError(f"config key {name!r} must be two integers, at least "
                             f"{low[0]} x {low[1]}, got {list(v)}")
    if cfg.classifier == "segment":
        # the segment sampler's slices (classify.SLICES) are hard-coded for this crop geometry
        # (segments.derive_slices agrees, tested); any other values would sample the wrong pixels
        if tuple(cfg.crop_size) != SEGMENT_CROP:
            raise ValueError(f"config key 'crop_size' must be {list(SEGMENT_CROP)} with the "
                             f"segment classifier, got {list(cfg.crop_size)}")
        if cfg.cell_margin != SEGMENT_MARGIN:
            raise ValueError(f"config key 'cell_margin' must be {SEGMENT_MARGIN} with the "
                             f"segment classifier, got {cfg.cell_margin!r}")


def _check_types(data):
    ref = Config()
    for k, v in data.items():
        d = getattr(ref, k)
        if d is None:
            if v is not None and not isinstance(v, str):
                raise ValueError(f"config key {k!r} must be a string or null")
        elif isinstance(d, bool):
            if not isinstance(v, bool):
                raise ValueError(f"config key {k!r} must be a boolean")
        elif isinstance(d, int):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"config key {k!r} must be an integer")
        elif isinstance(d, float):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"config key {k!r} must be a number")
        elif isinstance(d, str):
            if not isinstance(v, str):
                raise ValueError(f"config key {k!r} must be a string")
        elif isinstance(d, tuple):
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"config key {k!r} must be a list")
            if k != "locators" and len(v) != len(d):
                raise ValueError(f"config key {k!r} must have {len(d)} entries")
            if k == "locators" and not all(isinstance(x, str) for x in v):
                raise ValueError("locators must be strings")
            if k != "locators" and not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                           for x in v):
                raise ValueError(f"config key {k!r} must hold numbers")


def load_config(path=None) -> Config:
    p = Path(path) if path is not None else DEFAULT_DIR / "config.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    names = {f.name for f in fields(Config) if not f.name.startswith("_")}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    _check_types(data)
    kw = {k: (tuple(v) if k in _TUPLES else v) for k, v in data.items()}
    cfg = Config(**kw)
    validate_config(cfg)
    cfg._config_dir = str(p.parent)
    return cfg


def calibration_path(cfg: Config) -> Path:
    if cfg.calibration_dir:
        return Path(cfg.calibration_dir)
    if cfg._config_dir:
        return Path(cfg._config_dir)
    return DEFAULT_DIR


@dataclass
class Calibration:
    channel: str
    l_ratio: tuple
    a_offset: tuple
    b_offset: tuple
    abs_lab_median: tuple
    n_digits: int
    left: float
    right: float
    top: float
    bottom: float
    pitch: float
    digit_width: float
    reference_path: Path | None = None
    reference_corners: list | None = None
    quad_margin: tuple | None = None


def load_calibration(cfg: Config) -> Calibration:
    d = calibration_path(cfg)
    g = json.loads((d / "glass.json").read_text(encoding="utf-8"))
    lay = json.loads((d / "layout.json").read_text(encoding="utf-8"))
    if int(lay["n_digits"]) != cfg.n_digits:
        raise ValueError(
            f"layout n_digits {lay['n_digits']} != config n_digits {cfg.n_digits}")
    ref_path, ref_corners = None, None
    rj = d / "reference.json"
    if rj.exists():
        r = json.loads(rj.read_text(encoding="utf-8"))
        ref_path = d / r["image"]
        ref_corners = r["corners"]
    return Calibration(
        channel=g["channel"], l_ratio=tuple(g["l_ratio"]),
        a_offset=tuple(g["a_offset"]), b_offset=tuple(g["b_offset"]),
        abs_lab_median=tuple(g.get("abs_lab_median", (0, 0, 0))),
        n_digits=int(lay["n_digits"]), left=lay["left"], right=lay["right"],
        top=lay["top"], bottom=lay["bottom"], pitch=lay["pitch"],
        digit_width=lay.get("digit_width", 0.68),
        reference_path=ref_path, reference_corners=ref_corners,
        quad_margin=tuple(g["quad_margin"]) if g.get("quad_margin") else None)
