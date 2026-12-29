"""Regression and mutation-killing tests added after the external review."""
import dataclasses
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from meter_ocr import synth
from meter_ocr.calibrate import calibrate
from meter_ocr.classify import SegmentClassifier
from meter_ocr.cli import main
from meter_ocr.config import load_calibration, load_config
from meter_ocr.locate import TemplateLocator, build_template
from meter_ocr.normalise import normalise
from meter_ocr.pipeline import MeterReader
from meter_ocr.report import collect_dataset
from meter_ocr.types import DigitInfo, Reading
from conftest import SYNTH_CFG, sample_frame


def frame(text="7043955", **kw):
    return synth.render_frame(text, **kw).frame


def vtext(v):
    return f"{v // 1000}.{v % 1000:03d}"


def no_locators(r, monkeypatch):
    monkeypatch.setattr(r, "_locate_contour", lambda work: None)
    monkeypatch.setattr(r, "_locate_template", lambda work: None)


# ------------------------------------------------------------- 1. sub-saturation glare
@pytest.mark.parametrize("text,cells,b", [
    ("4200810", (0,), 1.0), ("4200810", (0,), 0.97), ("4200810", (0,), 0.95),
    ("4200810", (0,), 0.9), ("4200810", (0,), 0.8), ("4200810", (0,), 0.7),
    ("4200810", (0, 1), 0.8), ("4234810", (0, 1, 2), 0.8),
])
def test_subsaturation_glare_never_wrong_ok(reader, text, cells, b):
    rd = reader.read(frame(text, glare_cells=cells, brightness=b))
    if rd.status == "ok":
        assert rd.value_text == vtext(int(text))
    assert all(rd.digits[c].glare for c in cells) or rd.status != "ok"


@pytest.mark.parametrize("b", [0.97, 0.8, 0.7])
def test_subsaturation_glare_with_reference(reader, b):
    rd = reader.read(frame("4200810", glare_cells=(0,), brightness=b),
                     reference_value="4200.800", reference_age_s=300)
    assert rd.status == "ok" and rd.value == 4200.810
    assert rd.digits[0].glare and rd.digits[0].pinned


# ------------------------------------------------------------- 2. stale reference vs legible digits
def test_stale_reference_cannot_override_legible_glare_cells(reader):
    fr = frame("8750423", washout=0.5, brightness=1.25)
    rd = reader.read(fr, reference_value="8715.239", reference_age_s=300)
    assert rd.status != "ok"
    reader.reset_cache()
    rd = reader.read(fr)
    assert rd.status != "ok" or rd.value == 8750.423


# ------------------------------------------------------------- 3. stale cached corners
def test_cached_corners_after_camera_move(reader, monkeypatch):
    assert reader.read(frame()).status == "ok"
    no_locators(reader, monkeypatch)
    for kw in (dict(rot_deg=3.0), dict(shift=(-11.0, 2.5), rot_deg=2.6), dict(shift=(0, 7))):
        for text in ("7043953", "2410713"):
            rd = reader.read(frame(text, seed=1, **kw))
            assert rd.status != "ok", (kw, text, rd.value_text)
    # aligned cached read still works
    rd = reader.read(frame("7043953", seed=2))
    assert rd.status == "ok" and rd.locator == "cached" and rd.value == 7043.953


def test_cache_stores_geometry(reader):
    reader.read(frame())
    corners, shape, shear, off, pitch, ring = reader._cache
    assert shape == (720, 960) and abs(shear - 8) <= 1 and pitch > 0


# ------------------------------------------------------------- 5. cache rules
def soft_reader(cfg):
    return MeterReader(cfg, classifier=SegmentClassifier(temperature=6.0))


def test_cache_not_filled_on_non_ok(reader, monkeypatch):
    assert reader.read(frame("  235 C")).status == "not_a_reading"
    assert reader._cache is None
    no_locators(reader, monkeypatch)
    assert reader.read(frame()).status == "display_not_found"


def test_cache_not_filled_on_low_confidence(cfg, monkeypatch):
    r = soft_reader(cfg)
    assert r.read(frame()).status == "low_confidence"
    assert r._cache is None


def test_cached_low_confidence_rejected(reader, monkeypatch):
    f = frame()
    assert reader.read(f).status == "ok"
    reader.classifier = SegmentClassifier(temperature=6.0)
    no_locators(reader, monkeypatch)
    assert reader.read(f).status == "display_not_found"


def test_cache_not_updated_by_cached_read(reader, monkeypatch):
    f = frame()
    reader.read(f)
    before = reader._cache
    no_locators(reader, monkeypatch)
    rd = reader.read(f)
    assert rd.locator == "cached" and reader._cache is before


def test_cache_invalidated_by_shape_change(reader, monkeypatch):
    f = frame()
    assert reader.read(f).status == "ok"
    taller = np.vstack([f, f[-10:]])
    no_locators(reader, monkeypatch)
    assert reader.read(taller).status == "display_not_found"


# ------------------------------------------------------------- 5. dataset rules
def test_dataset_never_collects_glare(cfg, tmp_path):
    r = MeterReader(dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"),
                                        dataset_min_conf_pct=0))
    rd = r.read(frame(glare_cells=(1,)), reference_value=7043.9, reference_age_s=300)
    assert rd.status == "ok" and rd.digits[1].glare
    names = [p.name for p in (tmp_path / "ds").rglob("*.png")]
    assert len(names) == 6 and not any(n.endswith("_p1.png") for n in names)


def test_dataset_respects_min_conf(cfg, tmp_path):
    r = MeterReader(dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"),
                                        dataset_min_conf_pct=100.1))
    assert r.read(frame()).status == "ok"
    assert not (tmp_path / "ds").exists()


def test_dataset_not_for_low_confidence(cfg, tmp_path):
    r = MeterReader(dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"),
                                        dataset_min_conf_pct=0),
                    classifier=SegmentClassifier(temperature=6.0))
    assert r.read(frame()).status == "low_confidence"
    assert not (tmp_path / "ds").exists()


def test_shipped_default_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.dataset_dir is None
    assert MeterReader(cfg).read(sample_frame()).status == "ok"
    assert load_config(SYNTH_CFG).dataset_dir is None
    assert list(tmp_path.rglob("*")) == []


def test_dataset_requires_per_digit_confidence(cfg, tmp_path):
    c = dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"), dataset_min_conf_pct=0)
    digits = [DigitInfo(i, str(i), 0.5 if i == 3 else 0.99, False, False) for i in range(7)]
    rd = Reading("ok", 1.0, "1.000", 99.9, True, "contour", digits)
    ev = SimpleNamespace(split=SimpleNamespace(crops=np.full((7, 32, 20), 0.5, np.float32),
                                               glare=np.zeros(7, bool)),
                         decode=SimpleNamespace(n_leading=0))
    written = collect_dataset(rd, ev, c)
    assert len(written) == 6 and not any(p.name.endswith("_p3.png") for p in written)


# ------------------------------------------------------------- 5. CLI exit codes
def test_cli_exit_codes(tmp_path, capsys):
    f = tmp_path / "f.png"
    main(["synth", "--value", "7043.955", "--out", str(f)])
    assert main(["read", str(f), "--ref", "7050.000", "--config", str(SYNTH_CFG)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "reference_conflict"
    g = tmp_path / "nr.png"
    main(["synth", "--text", "  235 C", "--out", str(g)])
    capsys.readouterr()
    assert main(["read", str(g), "--config", str(SYNTH_CFG)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "not_a_reading"
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((480, 640, 3), 128, np.uint8))
    assert main(["read", str(blank)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "display_not_found"


# ------------------------------------------------------------- 5. allow_180 tie, template inliers
def test_allow_180_tie_keeps_upright(cfg):
    r = MeterReader(dataclasses.replace(cfg, allow_180=True))
    rd = r.read(frame("  235 C"))
    assert rd.status == "not_a_reading"
    assert rd.digits[0].digit == "blank" and rd.digits[6].digit == "other"


def test_template_enforces_min_inliers(cfg):
    cal = load_calibration(cfg)
    work = normalise(frame()).bgr
    assert TemplateLocator(cfg, build_template(cfg, cal))(work) is not None
    strict = dataclasses.replace(cfg, min_inliers=10 ** 6)
    assert TemplateLocator(strict, build_template(strict, cal))(work) is None


# ------------------------------------------------------------- 6. minor fixes
def test_calibrate_n_digits_in_config(tmp_path):
    fr = synth.render_frame("7043955")
    calibrate(fr.frame, fr.corners, tmp_path, n_digits=6)
    assert json.loads((tmp_path / "config.json").read_text())["n_digits"] == 6
    assert json.loads((tmp_path / "layout.json").read_text())["n_digits"] == 6


@pytest.mark.parametrize("bad", ["abc", "", True, float("nan"), float("inf")])
def test_invalid_reference_raises(reader, bad):
    with pytest.raises(ValueError):
        reader.read(frame(), reference_value=bad)


def test_synth_non_ascii_path(tmp_path):
    d = tmp_path / "ünï ключ"
    d.mkdir()
    out = d / "счётчик.png"
    assert main(["synth", "--value", "7043.955", "--out", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 0


def test_config_validation(tmp_path):
    for text in ("[]", "3", '{"n_digits": "7"}', '{"n_digits": true}', '{"canvas_size": [352]}',
                 '{"allow_180": 1}', '{"conf_accept": "x"}'):
        p = tmp_path / "c.json"
        p.write_text(text)
        with pytest.raises(ValueError):
            load_config(p)
    p.write_text('{"conf_accept": 0.8, "canvas_size": [352, 112]}')
    assert load_config(p).conf_accept == 0.8


def test_output_errors_do_not_lose_reading(reader, tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with caplog.at_level("WARNING"):
        rd = reader.read(frame(), debug_dir=blocker / "sub")
    assert rd.status == "ok" and rd.value == 7043.955
    assert "could not write" in caplog.text
    rd = reader.read(b"junk", debug_dir=blocker / "sub")
    assert rd.status == "bad_input"


# ------------------------------------------------------------- round 2
GRID = [(cells, w, b) for cells in ((0,), (0, 1), (0, 1, 2))
        for w in (0.15, 0.3, 0.45, 0.55) for b in (0.7, 0.85, 1.0)]


@pytest.mark.parametrize("cells,w,b", GRID)
def test_leading_glare_washout_grid_never_wrong_ok(reader, cells, w, b):
    text = {1: "4200810", 2: "4200810", 3: "9534810"}[len(cells)]
    reader.reset_cache()
    rd = reader.read(frame(text, glare_cells=cells, washout=w, brightness=b))
    if rd.status == "ok":
        assert rd.value_text == vtext(int(text))


def test_washed_cell_flagged_below_saturation(reader):
    rd = reader.read(frame("4200810", glare_cells=(0,), washout=0.4, brightness=0.9))
    assert rd.digits[0].glare is True or rd.status != "ok"
    assert rd.status != "ok" or rd.value == 4200.810


def test_rot180_rectified_carries_pre(cfg):
    r = MeterReader(dataclasses.replace(cfg, allow_180=True))
    f = cv2.rotate(frame("4200810", glare_cells=(0,), washout=0.4, brightness=0.9),
                   cv2.ROTATE_180)
    rd = r.read(f)
    if rd.status == "ok":
        assert rd.value_text == "4200.810"
    assert rd.status == "ok" or rd.status in ("low_confidence", "not_a_reading",
                                               "display_not_found")


def test_cache_accepts_aligned_reads_from_narrow_fill(reader, monkeypatch):
    assert reader.read(frame("1111111")).status == "ok"
    no_locators(reader, monkeypatch)
    for i, text in enumerate(("7043955", "2410713", "9876543")):
        rd = reader.read(frame(text, seed=i + 2))
        assert rd.status == "ok" and rd.locator == "cached" and rd.value_text == vtext(int(text))


def test_cache_from_template_located_frame(reader, monkeypatch):
    rd = reader.read(frame("7043955", washout=0.5))
    assert rd.status == "ok" and rd.locator == "template"
    assert reader._cache is not None
    no_locators(reader, monkeypatch)
    rd = reader.read(frame("7043955", seed=3))
    assert rd.status == "ok" and rd.locator == "cached"


def test_cache_filled_under_blur(reader, monkeypatch):
    assert reader.read(frame(blur_sigma=1.2)).status == "ok"
    no_locators(reader, monkeypatch)
    for i, b in enumerate((0.0, 0.8, 1.2)):
        rd = reader.read(frame("7043955", blur_sigma=b, seed=i + 5))
        assert rd.status == "ok" and rd.locator == "cached", b


def test_contour_wrong_quad_falls_through_to_template(cfg, monkeypatch):
    fr = synth.render_frame("7043955")
    bad = fr.corners + np.float32([0, 60])            # spans the strap
    off = MeterReader(dataclasses.replace(cfg, contour_ring_max=9.0, locators=("contour",)))
    monkeypatch.setattr(off, "_locate_contour", lambda work: bad)
    assert off.read(fr.frame).status != "ok"
    r = MeterReader(cfg)
    monkeypatch.setattr(r, "_locate_contour", lambda work: bad)
    rd = r.read(fr.frame)
    assert rd.status == "ok" and rd.value == 7043.955 and rd.locator == "template"


def test_non_ok_contour_falls_through(cfg, monkeypatch):
    """A validated but misplaced contour quad must not end the search."""
    fr = synth.render_frame("7043955")
    r = MeterReader(dataclasses.replace(cfg, contour_ring_max=9.0))
    monkeypatch.setattr(r, "_locate_contour", lambda work: fr.corners + np.float32([0, -30]))
    rd = r.read(fr.frame)
    assert rd.status == "ok" and rd.value == 7043.955 and rd.locator == "template"
    # nothing reads ok: the best non-ok reading is returned, and the cache is not used
    assert r.read(synth.render_frame("  235 C").frame).status == "not_a_reading"


# ---- isolated cache checks: doctor the stored cache so that exactly one check can fire
def _doctored(reader, monkeypatch, **delta):
    reader.read(frame())
    c = list(reader._cache)
    names = ["corners", "shape", "shear", "off", "pitch", "ring"]
    for k, v in delta.items():
        c[names.index(k)] += v
    reader._cache = tuple(c)
    no_locators(reader, monkeypatch)
    return reader.read(frame(seed=2))


def test_cache_untouched_is_accepted(reader, monkeypatch):
    assert _doctored(reader, monkeypatch).locator == "cached"


@pytest.mark.parametrize("delta", [dict(ring=-0.5), dict(shear=3.0), dict(shear=-3.0),
                                   dict(off=3.0), dict(off=-3.0), dict(pitch=1.0),
                                   dict(pitch=-1.0)])
def test_each_cache_check_alone_rejects(reader, monkeypatch, delta):
    assert _doctored(reader, monkeypatch, **delta).status == "display_not_found"


@pytest.mark.parametrize("delta", [dict(shear=1.5), dict(off=1.5), dict(pitch=0.3),
                                   dict(ring=-0.05)])
def test_cache_within_tolerance_accepted(reader, monkeypatch, delta):
    assert _doctored(reader, monkeypatch, **delta).locator == "cached"


# ---- dataset collector, isolated
def _ev(glare=None):
    return SimpleNamespace(split=SimpleNamespace(
        crops=np.full((7, 32, 20), 0.5, np.float32),
        glare=np.zeros(7, bool) if glare is None else np.array(glare)),
        decode=SimpleNamespace(n_leading=0))


def _digits(p=0.99):
    return [DigitInfo(i, str(i), p, False, False) for i in range(7)]


def test_collect_dataset_skips_low_confidence(cfg, tmp_path):
    c = dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"), dataset_min_conf_pct=0)
    rd = Reading("low_confidence", 1.0, "1.000", 99.9, True, "contour", _digits())
    assert collect_dataset(rd, _ev(), c) == []
    rd = Reading("ok", 1.0, "1.000", 99.9, True, "contour", _digits())
    assert len(collect_dataset(rd, _ev(), c)) == 7


def test_collect_dataset_skips_glare_cell(cfg, tmp_path):
    c = dataclasses.replace(cfg, dataset_dir=str(tmp_path / "ds"), dataset_min_conf_pct=0)
    rd = Reading("ok", 1.0, "1.000", 99.9, True, "contour", _digits())
    written = collect_dataset(rd, _ev(glare=[0, 0, 0, 1, 0, 0, 0]), c)
    assert len(written) == 6 and not any(p.name.endswith("_p3.png") for p in written)


# ---- geometry inpaint dilation
def test_glare_halo_does_not_become_ink(cfg):
    """Partly-lit pixels on the rim of a saturated block must not turn into ink."""
    from meter_ocr.rectify import make_canvas
    for seed, ramp, limit in ((1, 3, 20), (2, 3, 20)):
        rng = np.random.default_rng(seed)
        prof = np.zeros(352)
        prof[100:131] = 135
        for k in range(ramp):
            v = 135 * (k + 1) / (ramp + 1)
            prof[100 - ramp + k] = v
            prof[131 + ramp - 1 - k] = v
        canvas = np.clip(120 + rng.normal(0, 2, (112, 352)) + prof[None], 0, 255).astype(np.uint8)
        rect = make_canvas(canvas, cfg)
        assert rect.glare_mask[:, 100:131].all()
        assert int((rect.binary > 0).sum()) <= limit, (seed, ramp)


# ---- strict glare pin policy
def test_strict_glare_pin(cfg):
    from meter_ocr.decode import decode
    from conftest import probs_for
    p = probs_for("4200810")
    g = [False, False, True, False, False, False, False]
    assert cfg.strict_glare_pin is True  # shipped default (user decision 2026-12-10)
    off = dataclasses.replace(cfg, strict_glare_pin=False)
    r = decode(p, g, "4200.800", 300, off)
    assert r.status == "ok" and r.v == 4200810
    on = dataclasses.replace(cfg, strict_glare_pin=True)
    r = decode(p, g, "4200.800", 300, on)
    assert r.status == "low_confidence" and r.v == 4200810
    # a glare cell that is also pinned over the wide range does not trigger the cap
    r = decode(p, [True] + [False] * 6, "4200.800", 300, on)
    assert r.status == "ok"
    # no glare: unaffected
    assert decode(p, [False] * 7, "4200.800", 300, on).status == "ok"
