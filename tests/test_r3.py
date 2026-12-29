"""Regression and mutation-killing tests added after review round 3 (F1-F7)."""
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from meter_ocr import synth
from meter_ocr import calibrate as calmod
from meter_ocr.calibrate import calibrate
from meter_ocr.classify import make_classifier
from meter_ocr.cli import main
from meter_ocr.config import load_config
from meter_ocr.locate import find_dial, locate_contour
from meter_ocr.config import load_calibration
from meter_ocr.pipeline import MeterReader
from meter_ocr.rectify import make_canvas
from meter_ocr.split import split
from conftest import DATA


def frame(text="7043955", **kw):
    return synth.render_frame(text, **kw).frame


def no_locators(r, monkeypatch):
    monkeypatch.setattr(r, "_locate_contour", lambda work: None)
    monkeypatch.setattr(r, "_locate_template", lambda work: None)


def scripted(r, monkeypatch, statuses):
    """Replace the decode status of successive canvases (1st = contour, 2nd = template ...)."""
    orig = r._decode_canvas
    calls = []

    def fake(rect, ref, age):
        sr, dr, rot, gray = orig(rect, ref, age)
        s = statuses[len(calls)]
        calls.append(s)
        keep = s in ("ok", "low_confidence")
        return sr, dataclasses.replace(dr, status=s, v=dr.v if keep else None), rot, gray

    monkeypatch.setattr(r, "_decode_canvas", fake)
    return calls


# ------------------------------------------------------------------ F1: offset at its bound
# seed 6 frame 360 of augment() (tools of the r3 review): the contour quad cuts off the last
# digit, the grid fit sits at its +18 px bound and reads "7043.959" with status ok.
OFFSET_FRAME = cv2.imread(str(DATA / "frame_offset_bound.png"))
OFFSET_MODES = [dict(), dict(reference_value=7043.734, reference_age_s=300),
                dict(reference_value=7043.646), dict(reference_value=7041.777),
                dict(reference_value=7043.955, reference_age_s=24)]


@pytest.mark.parametrize("disagree", [0.05, 0.0])
@pytest.mark.parametrize("kw", OFFSET_MODES)
def test_cut_digit_frame_is_never_a_wrong_ok(kw, disagree):
    """With the locator-disagreement rule off, the offset-bound rule alone must stop it."""
    r = MeterReader(dataclasses.replace(load_config(), locator_disagree=disagree))
    rd = r.read(OFFSET_FRAME, **kw)
    assert rd.status != "ok" or rd.value_text == "7043.955", rd
    if rd.status == "ok":
        assert rd.locator != "contour"


def test_offset_bound_contour_reading_is_only_a_fallback():
    cfg = dataclasses.replace(load_config(), locator_disagree=0.0)
    r = MeterReader(cfg)
    quad = r._locate_contour(OFFSET_FRAME)
    assert quad is not None
    rd = r.read(OFFSET_FRAME, reference_value=7043.734, reference_age_s=300)
    assert rd.locator != "contour" or rd.status != "ok"
    r.reset_cache()
    r._locate_template = lambda work: None              # nothing else to fall through to
    rd = r.read(OFFSET_FRAME, reference_value=7043.734, reference_age_s=300)
    assert rd.status == "low_confidence" and rd.locator == "contour"
    assert r._cache is None                             # never cached


def test_template_quad_at_the_bound_is_capped():
    cfg = dataclasses.replace(load_config(), locator_disagree=0.0)
    r = MeterReader(cfg)
    quad = r._locate_contour(OFFSET_FRAME)
    r._locate_contour = lambda work: None
    r._locate_template = lambda work: quad              # the same bad quad, from the template
    rd = r.read(OFFSET_FRAME, reference_value=7043.734, reference_age_s=300)
    assert rd.status == "low_confidence" and rd.locator == "template"


def test_offset_bound_is_exposed_by_split(cfg, cal):
    from meter_ocr import synth as sy
    sr = split(make_canvas(sy.render_lcd_canvas("7043955"), cfg), cfg, cal)
    assert sr.offset_max_px == round(0.05 * cfg.canvas_size[0]) == 18
    assert abs(sr.offset_px) < sr.offset_max_px


def test_locator_disagreement_prefers_template(cfg, monkeypatch):
    fr = synth.render_frame("7043955")
    off = MeterReader(dataclasses.replace(cfg, locator_disagree=0.0))
    shifted = fr.corners + np.float32([0.1 * 300, 0])      # a template quad 10% of the width off
    monkeypatch.setattr(off, "_locate_template", lambda work: shifted)
    assert off.read(fr.frame).status == "ok"
    on = MeterReader(cfg)
    monkeypatch.setattr(on, "_locate_template", lambda work: shifted)
    rd = on.read(fr.frame)
    assert rd.status != "ok" and rd.locator == "template"
    # a 2% disagreement is not a disagreement
    near = MeterReader(cfg)
    monkeypatch.setattr(near, "_locate_template", lambda work: fr.corners + np.float32([5, 0]))
    assert near.read(fr.frame).status == "ok" and near.read(fr.frame).locator == "contour"


def test_locator_disagreement_without_a_template(cfg, monkeypatch):
    r = MeterReader(dataclasses.replace(cfg, locators=("contour",)))
    called = []
    monkeypatch.setattr(r, "_locate_template", lambda work: called.append(1))
    assert r.read(frame()).status == "ok" and not called


# ------------------------------------------------------------------ F5: pipeline fall-through
def test_reference_conflict_falls_through(cfg, monkeypatch):
    r = MeterReader(cfg)
    scripted(r, monkeypatch, ["reference_conflict", "ok"])
    rd = r.read(frame())
    assert rd.status == "ok" and rd.locator == "template"


def test_not_a_reading_falls_through(cfg, monkeypatch):
    r = MeterReader(cfg)
    scripted(r, monkeypatch, ["not_a_reading", "ok"])
    assert r.read(frame()).locator == "template"


def test_low_confidence_does_not_fall_through(cfg, monkeypatch):
    r = MeterReader(cfg)
    calls = scripted(r, monkeypatch, ["low_confidence", "ok"])
    rd = r.read(frame())
    assert rd.status == "low_confidence" and rd.locator == "contour" and len(calls) == 1


@pytest.mark.parametrize("order", [["reference_conflict", "not_a_reading"],
                                   ["not_a_reading", "reference_conflict"]])
def test_fallback_ranking_prefers_reference_conflict(cfg, monkeypatch, order):
    r = MeterReader(cfg)
    scripted(r, monkeypatch, order)
    assert r.read(frame()).status == "reference_conflict"


def test_cached_locator_is_skipped_after_a_fallback(cfg, monkeypatch):
    r = MeterReader(cfg)
    assert r.read(frame()).status == "ok" and r._cache is not None
    calls = scripted(r, monkeypatch, ["reference_conflict", "reference_conflict", "ok"])
    rd = r.read(frame(seed=3))
    assert rd.status == "reference_conflict" and len(calls) == 2


# ------------------------------------------------------------------ F5: glare ink lift
def _lit_cell_canvas(alpha, cell=2):
    r = synth.ROW
    base = synth.render_lcd_canvas("4200810").astype(np.float32)
    pitch, left = r["pitch"] * 352, r["left"] * 352
    x0, x1 = int(left + cell * pitch), int(left + (cell + 1) * pitch)
    base[:, x0:x1] = (1 - alpha) * base[:, x0:x1] + alpha * 255
    return np.clip(base, 0, 255).astype(np.uint8)


def test_glare_ink_lift_is_bounded_from_above(cfg, cal):
    """A cell washed by 20% has its ink lifted by about 0.3 of the contrast: still glare."""
    def flags(alpha, lift):
        c = dataclasses.replace(cfg, glare_ink_lift=lift)
        return split(make_canvas(_lit_cell_canvas(alpha), c), c, cal).glare.tolist()

    assert cfg.glare_ink_lift == 0.25
    assert flags(0.2, cfg.glare_ink_lift)[2]                # washed: flagged
    assert not flags(0.2, 0.5)[2]                           # ... unless the veto is loose
    assert not flags(0.1, cfg.glare_ink_lift)[2]            # lit but legible: vetoed
    assert flags(0.1, 0.0)[2]                               # (and flagged without the veto)


# ------------------------------------------------------------------ F5: contour locator
def _scene(w=1500, h=800, dial=(50, 50, 1400, 700)):
    img = np.full((h, w, 3), 30, np.uint8)
    cv2.rectangle(img, dial[:2], (dial[0] + dial[2] - 1, dial[1] + dial[3] - 1), synth.DIAL_FILL, -1)
    return img


def _glass(img, x0, y0, w, h):
    cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), synth.GLASS, -1)


def test_dial_merge_fraction():
    cfg = load_config(DATA / "synth_calibration" / "config.json")

    def area(blob_h):
        img = _scene(2100, 800, (50, 50, 800, 600))             # dial blob of 480000 px
        cv2.rectangle(img, (1000, 100), (1399, 99 + blob_h), synth.DIAL_FILL, -1)  # 400 wide
        return find_dial(img, cfg).area

    solo = find_dial(_scene(2100, 800, (50, 50, 800, 600)), cfg).area
    assert solo < 485000
    assert area(480) > 1.5 * solo          # a blob 0.4 of the dial belongs to it (strap split)
    assert area(120) < 1.05 * solo         # a blob 0.1 of the dial does not


def test_contour_rejects_a_ragged_glass_candidate(cfg):
    cal = load_calibration(cfg)
    img = _scene(1500, 800, (50, 50, 1400, 700))
    _glass(img, 600, 300, 300, 107)                              # the real glass, 32100 px
    _glass(img, 400, 480, 420, 150)                              # larger decoy ...
    for x in range(420, 820, 40):                                # ... cut into a comb
        cv2.rectangle(img, (x, 480), (x + 19, 600), synth.DIAL_FILL, -1)
    q = locate_contour(img, cfg, cal)
    assert q is not None
    cx, cy = np.asarray(q).mean(axis=0)
    assert abs(cx - 750) < 10 and abs(cy - 353) < 10, (cx, cy)


def _decoy_scene(n):
    img = _scene(1500, 800, (50, 50, 1400, 700))
    _glass(img, 600, 300, 300, 107)
    for i in range(n):                                           # squares: aspect rejects them
        _glass(img, 80 + (i % 7) * 195, 80 if i < 7 else 480, 190, 185)
    return img


@pytest.mark.parametrize("n,found", [(0, True), (1, True), (5, True), (7, False)])
def test_contour_candidate_limit(cfg, n, found):
    """The six largest candidates are examined; a real glass ranked below them is not found."""
    cal = load_calibration(cfg)
    q = locate_contour(_decoy_scene(n), cfg, cal)
    assert (q is not None) == found


# ------------------------------------------------------------------ F5/F7: calibrate
def _shrunk(fr, s):
    cen = fr.corners.mean(axis=0)
    return (cen + (fr.corners - cen) * s).astype(np.float32)


def test_calibrate_warns_when_the_ring_is_glass_coloured(tmp_path):
    fr = synth.render_frame("7043955")
    info = calibrate(fr.frame, _shrunk(fr, 0.5), tmp_path)        # annotation inside the glass
    assert any("dial ring" in w for w in info["warnings"])
    assert info["glass"]["ring_fraction"] > calmod.RING_MAX


def test_calibrate_refuses_an_implausible_margin(tmp_path):
    fr = synth.render_frame("7043955")
    info = calibrate(fr.frame, _shrunk(fr, 0.5), tmp_path)
    assert info["glass"]["quad_margin"] is None
    assert any("contour locator does not find" in w for w in info["warnings"])
    assert json.loads((tmp_path / "glass.json").read_text())["quad_margin"] is None


def test_calibrate_gap_fraction_keeps_the_dial_outside(tmp_path, monkeypatch):
    """Pale glass: the padded range must stop short of the dial colour."""
    monkeypatch.setattr(synth, "GLASS", (185, 200, 190))
    fr = synth.render_frame("7043955")
    info = calibrate(fr.frame, fr.corners, tmp_path)
    g = info["glass"]
    assert g["l_ratio"][1] < 0.95 and not (g["l_ratio"][0] <= 1 <= g["l_ratio"][1])


@pytest.mark.parametrize("corners", [
    [(10, 10), (10, 10), (10, 10), (10, 10)],                     # a point
    [(100, 100), (200, 100), (300, 100), (400, 100)],             # a line
    [(100, 100), (103, 100), (103, 102), (100, 102)],             # tiny
    [(100, 100), (200, 100), (float("nan"), 150), (100, 150)],
    [(-50, 100), (200, 100), (200, 150), (-50, 150)],             # outside the image
    [(100, 100), (200000, 100), (200000, 150), (100, 150)],
])
def test_calibrate_rejects_degenerate_corners(tmp_path, corners):
    fr = synth.render_frame("7043955")
    out = tmp_path / "cal"
    with pytest.raises(ValueError):
        calibrate(fr.frame, corners, out)
    assert not out.exists()


@pytest.mark.parametrize("kw", [
    dict(layout=(0.8, 0.1, 0.2, 0.8)), dict(layout=(0.1, 0.1, 0.2, 0.8)),
    dict(layout=(0.1, 0.8, 0.8, 0.2)), dict(layout=(0.1, 0.8, 0.5, 0.5)),
    dict(layout=(-0.1, 0.8, 0.2, 0.8)), dict(layout=(0.1, 1.2, 0.2, 0.8)),
    dict(layout=(0.1, float("nan"), 0.2, 0.8)), dict(layout=(0.1, 0.8, 0.2)),
    dict(n_digits=0), dict(n_digits=-3), dict(digit_width=0.0), dict(digit_width=1.5),
])
def test_calibrate_rejects_bad_layout(tmp_path, kw):
    fr = synth.render_frame("7043955")
    out = tmp_path / "cal"
    with pytest.raises(ValueError):
        calibrate(fr.frame, fr.corners, out, **kw)
    assert not out.exists()


def test_calibrate_accepts_a_good_layout(tmp_path):
    fr = synth.render_frame("7043955")
    info = calibrate(fr.frame, fr.corners, tmp_path, layout=(0.06, 0.8, 0.22, 0.78),
                     digit_width=0.68)
    assert info["layout"]["n_digits"] == 7


def test_calibrate_cli_bad_input_exits_1_and_writes_nothing(tmp_path, capsys):
    fr = synth.render_frame("7043955")
    img = tmp_path / "f.png"
    cv2.imwrite(str(img), fr.frame)
    out = tmp_path / "cal"
    good = " ".join(f"{x},{y}" for x, y in fr.corners)
    for extra in (["--layout", "0.8,0.1,0.2,0.8"], ["--n-digits", "0"],
                  ["--layout", "0.1,0.8,0.8,0.2"]):
        assert main(["calibrate", str(img), "--corners", good, "--out", str(out)] + extra) == 1
        assert "error:" in capsys.readouterr().err
        assert not out.exists()
    assert main(["calibrate", str(img), "--corners", "5,5 5,5 5,5 5,5", "--out", str(out)]) == 1
    assert "degenerate" in capsys.readouterr().err and not out.exists()


# ------------------------------------------------------------------ F3: non-digit mass
@pytest.mark.parametrize("gamma", [2.3, 2.6, 3.0])
def test_dark_exposure_with_a_reference_one_litre_above_is_not_ok(gamma):
    """r3 F3: gamma >= 2.3 darkens the first digit to 'other'; with a reference 1 litre too
    high the pinned decode used to give 7049.955 ok."""
    from conftest import sample_frame
    from meter_ocr.normalise import normalise
    work = normalise(sample_frame()).bgr
    fr = (255 * (work / 255.0) ** gamma).astype(np.uint8)
    r = MeterReader(load_config())
    for kw in (dict(reference_value=7043.956), dict(reference_value=7043.956, reference_age_s=300),
               dict(reference_value=7043.900)):
        r.reset_cache()
        rd = r.read(fr, **kw)
        assert rd.status != "ok" or rd.value_text == "7043.955", (gamma, kw, rd)


# ------------------------------------------------------------------ F1: the bound itself
def _force_offset(monkeypatch, offsets):
    """Make the successive split() calls report the given grid offsets."""
    import meter_ocr.pipeline as pl
    real = pl.split
    calls = []

    def fake(rect, cfg, cal):
        sr = real(rect, cfg, cal)
        if len(calls) < len(offsets):
            sr = dataclasses.replace(sr, offset_px=float(offsets[len(calls)]))
        calls.append(1)
        return sr

    monkeypatch.setattr(pl, "split", fake)


def test_contour_at_the_bound_gives_way_to_the_template(cfg, monkeypatch):
    _force_offset(monkeypatch, [18])
    rd = MeterReader(dataclasses.replace(cfg, locator_disagree=0.0)).read(frame())
    assert rd.status == "ok" and rd.locator == "template" and rd.value_text == "7043.955"


@pytest.mark.parametrize("off,capped", [(17, False), (-17, False), (18, True), (-18, True)])
def test_offset_bound_is_exact(cfg, monkeypatch, off, capped):
    _force_offset(monkeypatch, [off, off])
    r = MeterReader(dataclasses.replace(cfg, locators=("template",)))
    rd = r.read(frame())
    assert (rd.status == "low_confidence") == capped, rd


# ------------------------------------------------------------------ r4: locator disagreement
def test_locator_disagreement_default_is_three_percent(cfg, monkeypatch):
    """r4: 0.05 -> 0.03.  A template quad 4% off (between the two limits) now wins."""
    from meter_ocr.pipeline import _quad_gap
    from meter_ocr.locate import order_corners
    from meter_ocr.normalise import normalise
    assert cfg.locator_disagree == 0.03
    fr = synth.render_frame("7043955")
    contour = order_corners(MeterReader(cfg)._locate_contour(normalise(fr.frame).bgr))
    width = np.linalg.norm(contour[1] - contour[0])
    shifted = contour + np.float32([0.04 * width, 0])
    assert 0.03 < _quad_gap(shifted, contour) < 0.05
    r = MeterReader(cfg)
    monkeypatch.setattr(r, "_locate_template", lambda work: shifted)
    assert r.read(fr.frame).locator == "template"
    wide = MeterReader(dataclasses.replace(cfg, locator_disagree=0.05))
    monkeypatch.setattr(wide, "_locate_template", lambda work: shifted)
    assert wide.read(fr.frame).locator == "contour"


def test_quad_gap_is_the_largest_corner_distance():
    from meter_ocr.pipeline import _quad_gap
    a = np.float32([[0, 0], [100, 0], [100, 30], [0, 30]])
    b = a.copy()
    b[2] += [10, 0]                                   # one corner 10 px off, the others exact
    assert abs(_quad_gap(a, b) - 10 / 102.5) < 1e-6   # max / mean width (the mean distance: 0.024)
    assert _quad_gap(a, a) == 0.0


def test_yielding_contour_reading_stays_capped_as_the_fallback(cfg, monkeypatch):
    """r4: when the template quad disagrees but cannot be rectified, the contour reading is the
    fallback and must come back as low_confidence, not as the ok it was."""
    fr = synth.render_frame("7043955")
    r = MeterReader(cfg)
    tiny = fr.corners.mean(axis=0) + (fr.corners - fr.corners.mean(axis=0)) * 0.2
    monkeypatch.setattr(r, "_locate_template", lambda work: tiny)
    rd = r.read(fr.frame)
    assert rd.status == "low_confidence" and rd.locator == "contour" and rd.value_text == "7043.955"
    assert r._cache is None                           # a capped reading never fills the cache


def test_yield_does_not_replace_a_higher_ranked_fallback(cfg, monkeypatch):
    """r4: template first (reference_conflict, rank 2), then a contour read that ok but
    disagrees: the conflict stays the answer, the yielded read has rank 0."""
    fr = synth.render_frame("7043955")
    r = MeterReader(dataclasses.replace(cfg, locators=("template", "contour")))
    monkeypatch.setattr(r, "_locate_template", lambda work: fr.corners + np.float32([30, 0]))
    calls = scripted(r, monkeypatch, ["reference_conflict", "ok"])
    rd = r.read(fr.frame)
    assert len(calls) == 2 and rd.status == "reference_conflict"


def test_low_confidence_contour_at_the_bound_also_gives_way(cfg, monkeypatch):
    """r4: the offset-bound fall-through is for low_confidence readings too, not only ok."""
    _force_offset(monkeypatch, [18])
    r = MeterReader(dataclasses.replace(cfg, locator_disagree=0.0))
    scripted(r, monkeypatch, ["low_confidence", "ok"])
    rd = r.read(frame())
    assert rd.locator == "template" and rd.status == "ok"
