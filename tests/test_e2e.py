import dataclasses
import json

import cv2
import numpy as np
import pytest

from meter_ocr import synth
from meter_ocr.pipeline import MeterReader, read_meter

PARAMS = [
    dict(rot_deg=-25), dict(rot_deg=25), dict(scale=0.6), dict(scale=1.4),
    dict(tilt_x_deg=20), dict(tilt_y_deg=20), dict(blue_cast=True),
    dict(brightness=0.7), dict(brightness=1.3),
]
IDS = [",".join(f"{k}={v}" for k, v in p.items()) for p in PARAMS]


def frame(text="7043955", **kw):
    return synth.render_frame(text, **kw).frame


def test_frontal_no_reference(reader):
    rd = reader.read(frame())
    assert rd.status == "ok" and rd.value == 7043.955 and rd.value_text == "7043.955"
    assert rd.locator == "contour" and len(rd.digits) == 7 and rd.reference_used is False
    assert rd.confidence_pct >= 90


def test_frontal_with_reference(reader):
    rd = reader.read(frame(), reference_value=7043.900)
    assert rd.status == "ok" and rd.value == 7043.955 and rd.reference_used is True
    rd = reader.read(frame(), reference_value="7043.900", reference_age_s=300)
    assert rd.status == "ok" and all(d.pinned for d in rd.digits[:3])


@pytest.mark.parametrize("kw", PARAMS, ids=IDS)
def test_variations(reader, kw):
    rd = reader.read(frame(**kw))
    assert rd.status == "ok" and rd.value == 7043.955


def test_blur(reader):
    rd = reader.read(frame(blur_sigma=1.5))
    assert rd.status in ("ok", "low_confidence") and rd.value == 7043.955


def test_glare_on_pinned_digit(reader):
    fr = frame(glare_cells=(1,))
    rd = reader.read(fr, reference_value=7043.900, reference_age_s=300)
    assert rd.status == "ok" and rd.value == 7043.955
    assert rd.digits[1].glare and rd.digits[1].pinned and rd.digits[1].digit == "0"
    reader.reset_cache()
    rd = reader.read(fr)  # no reference: only that it does not crash
    assert rd.status in ("ok", "low_confidence", "reference_conflict", "not_a_reading",
                         "display_not_found")


def test_stale_reference(reader):
    rd = reader.read(frame(), reference_value=7050.000)
    assert rd.status == "reference_conflict" and rd.value is None
    assert rd.confidence_pct == 0.0 and rd.unconstrained_value == 7043.955


def test_leading_blanks(reader):
    rd = reader.read(frame("  12345"))
    assert rd.status == "ok" and rd.value == 12.345 and rd.value_text == "12.345"


def test_not_a_reading(reader):
    rd = reader.read(frame("  235 C"))
    assert rd.status == "not_a_reading" and rd.value is None and rd.value_text is None
    assert rd.confidence_pct == 0.0 and len(rd.digits) == 7


def test_rotated_180(cfg):
    r = MeterReader(dataclasses.replace(cfg, allow_180=True))
    f = frame()
    rd = r.read(cv2.rotate(f, cv2.ROTATE_180))
    assert rd.status == "ok" and rd.value == 7043.955
    r.reset_cache()
    rd = r.read(f)
    assert rd.status == "ok" and rd.value == 7043.955


def test_bad_reference_arguments(reader):
    f = frame()
    with pytest.raises(ValueError):
        reader.read(f, reference_value=-1)
    with pytest.raises(ValueError):
        reader.read(f, reference_value=7043.9, reference_age_s=-3)
    with pytest.raises(ValueError):
        reader.read(f, reference_value=10000)
    # age without a reference is ignored
    assert reader.read(f, reference_age_s=-3).status == "ok"


def test_read_meter_wrapper(reader):
    from conftest import sample_frame
    rd = read_meter(sample_frame())            # shipped default calibration = the real meter
    assert rd.status == "ok" and rd.value == 7043.955
    rd = read_meter(frame(), reader=reader)
    assert rd.status == "ok" and rd.value == 7043.955


def test_debug_dir(reader, tmp_path):
    d = tmp_path / "dbg"
    rd = reader.read(frame(rot_deg=10), reference_value=7043.9, reference_age_s=300,
                     debug_dir=d)
    names = {p.name for p in d.iterdir()}
    assert {"rectified.png", "overlay.png", "result.json"} <= names
    assert {f"digit_{i}.png" for i in range(7)} <= names
    assert cv2.imread(str(d / "rectified.png"), 0).shape == (112, 352)
    for i in range(7):
        assert cv2.imread(str(d / f"digit_{i}.png"), 0).shape == (32, 20)
    assert json.loads((d / "result.json").read_text()) == rd.to_dict()
    assert rd.artifacts["digits"] == [f"digit_{i}.png" for i in range(7)]
    assert cv2.imread(str(d / "overlay.png")).shape[:2] == (720, 960)


def test_debug_dir_no_display(reader, tmp_path):
    d = tmp_path / "dbg"
    rd = reader.read(b"garbage", debug_dir=d)
    assert [p.name for p in d.iterdir()] == ["result.json"]
    assert rd.artifacts == {"result": "result.json"}
    assert json.loads((d / "result.json").read_text()) == rd.to_dict()


def test_no_artifacts_without_debug_dir(reader):
    assert reader.read(frame()).artifacts is None


def test_dataset_collection(cfg, tmp_path):
    ds = tmp_path / "ds"
    r = MeterReader(dataclasses.replace(cfg, dataset_dir=str(ds), dataset_min_conf_pct=0))
    rd = r.read(frame("  12345"))
    assert rd.status == "ok"
    files = sorted(p.relative_to(ds).parts for p in ds.rglob("*.png"))
    assert len(files) == 7
    labels = sorted(f[0] for f in files)
    assert labels == sorted(["blank", "blank", "1", "2", "3", "4", "5"])
    for lab, name in files:
        assert name.endswith(".png") and "_p" in name


def test_dataset_off_by_default(reader, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reader.read(frame())
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.slow
def test_random_sweep(cfg):
    rng = np.random.default_rng(2026)
    reader = MeterReader(cfg)
    n_found = n_ref = n_ref_ok = 0
    wrong = []
    N = 60
    for i in range(N):
        v = int(rng.integers(0, 10 ** 7))
        text = f"{v:07d}"
        kw = dict(rot_deg=float(rng.uniform(-25, 25)), scale=float(rng.uniform(0.6, 1.4)),
                  tilt_x_deg=float(rng.uniform(-20, 20)), tilt_y_deg=float(rng.uniform(-20, 20)),
                  blur_sigma=float(rng.uniform(0, 1.5)), brightness=float(rng.uniform(0.7, 1.3)),
                  seed=i)
        fr = synth.render_frame(text, **kw).frame
        use_ref = i % 2 == 0
        ref = age = None
        if use_ref:
            ref = max(0.0, (v - rng.uniform(0, 400)) / 1000)
            ref = round(ref, 3)
            age = 300
        reader.reset_cache()
        rd = reader.read(fr, reference_value=ref, reference_age_s=age)
        if rd.status != "display_not_found":
            n_found += 1
        if rd.status == "ok" and rd.value_text != f"{v // 1000}.{v % 1000:03d}":
            wrong.append((i, text, rd.value_text, kw))
        if use_ref:
            n_ref += 1
            n_ref_ok += rd.status == "ok"
    assert not wrong, wrong
    assert n_found >= 0.95 * N, n_found
    assert n_ref_ok >= 0.80 * n_ref, (n_ref_ok, n_ref)
