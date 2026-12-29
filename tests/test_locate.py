import itertools

import numpy as np
import pytest

from meter_ocr import synth
from meter_ocr.config import load_calibration
from meter_ocr.locate import (TemplateLocator, build_template, locate_contour, order_corners,
                              validate_quad)
from meter_ocr.normalise import normalise

PARAMS = [
    dict(rot_deg=-25), dict(rot_deg=25), dict(scale=0.6), dict(scale=1.4),
    dict(tilt_x_deg=20), dict(tilt_y_deg=20), dict(blue_cast=True),
    dict(brightness=0.7), dict(brightness=1.3),
]
IDS = [",".join(f"{k}={v}" for k, v in p.items()) for p in PARAMS]


@pytest.fixture(scope="module")
def cal(cfg):
    return load_calibration(cfg)


@pytest.fixture(scope="module")
def tloc(cfg, cal):
    return TemplateLocator(cfg, build_template(cfg, cal))


def _err(found, truth):
    return float(np.linalg.norm(order_corners(found) - order_corners(truth), axis=1).max())


def test_contour_frontal(cfg, cal):
    fr = synth.render_frame("7043955")
    work = normalise(fr.frame).bgr
    c = locate_contour(work, cfg, cal)
    assert c is not None and _err(c, fr.corners) <= 4


@pytest.mark.parametrize("kw", PARAMS, ids=IDS)
def test_contour_params(cfg, cal, kw):
    fr = synth.render_frame("7043955", **kw)
    work = normalise(fr.frame).bgr
    c = locate_contour(work, cfg, cal)
    assert c is not None and _err(c, fr.corners) <= 5


@pytest.mark.parametrize("kw", PARAMS, ids=IDS)
def test_template_params(cfg, tloc, kw):
    fr = synth.render_frame("7043955", **kw)
    work = normalise(fr.frame).bgr
    res = tloc(work)
    assert res is not None
    corners, inliers = res
    assert inliers >= 15 and _err(corners, fr.corners) <= 6


def test_order_corners():
    base = np.array([[0, 0], [300, 0], [300, 107], [0, 107]], np.float64) - [150, 53]
    for ang in range(-40, 41, 10):
        a = np.radians(ang)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        quad = base @ R.T + [500, 400]
        for perm in itertools.permutations(range(4)):
            out = order_corners(quad[list(perm)])
            assert np.allclose(out, quad, atol=1e-3), (ang, perm)


def test_validate_quad_rules(cfg):
    good = np.array([[100, 100], [400, 100], [400, 207], [100, 207]], np.float32)
    canvas = np.tile(np.array([20, 200], np.uint8).repeat(56)[:, None], (1, 352))[:112]
    assert validate_quad(good, (720, 960), canvas, cfg)
    assert not validate_quad(good, (720, 960), np.full((112, 352), 100, np.uint8), cfg)
    narrow = np.array([[100, 100], [200, 100], [200, 140], [100, 140]], np.float32)
    assert not validate_quad(narrow, (720, 960), canvas, cfg)
    edge = good + [-98, 0]
    assert not validate_quad(edge, (720, 960), canvas, cfg)
    tall = np.array([[100, 100], [400, 100], [400, 400], [100, 400]], np.float32)
    assert not validate_quad(tall, (720, 960), canvas, cfg)
    bow = np.array([[100, 100], [400, 100], [150, 150], [100, 207]], np.float32)
    assert not validate_quad(bow, (720, 960), canvas, cfg)


# ---- orchestration-level locator tests (need the pipeline)
def test_partly_outside(reader):
    base = synth.render_frame("7043955")
    shift = (960 - 0.7 * 300 - base.corners[0, 0], 0)
    fr = synth.render_frame("7043955", shift=shift)
    assert fr.corners[:, 0].max() > 959 + 0.29 * 300 - 5
    assert reader.read(fr.frame).status == "display_not_found"


def test_washout_uses_template(reader):
    fr = synth.render_frame("7043955", washout=0.5)
    rd = reader.read(fr.frame)
    assert rd.locator == "template"
    assert rd.value == 7043.955


def test_cached_locator(reader, monkeypatch):
    good = synth.render_frame("7043955").frame
    rd = reader.read(good)
    assert rd.status == "ok" and rd.locator == "contour"
    monkeypatch.setattr(reader, "_locate_contour", lambda work: None)
    monkeypatch.setattr(reader, "_locate_template", lambda work: None)
    rd = reader.read(good)
    assert rd.locator == "cached" and rd.status == "ok"
    # (b) cached corners, but the display shows something that is not a reading
    bad = synth.render_frame("  235 C").frame
    assert reader.read(bad).status == "display_not_found"


def test_cached_requires_cache(reader, monkeypatch):
    monkeypatch.setattr(reader, "_locate_contour", lambda work: None)
    monkeypatch.setattr(reader, "_locate_template", lambda work: None)
    good = synth.render_frame("7043955").frame
    assert reader.read(good).status == "display_not_found"
