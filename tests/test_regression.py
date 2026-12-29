"""The real sample frame, read with the shipped default calibration."""
import json

import numpy as np
import pytest

from conftest import sample_frame
from meter_ocr.config import DEFAULT_DIR, load_calibration, load_config
from meter_ocr.locate import locate_contour, order_corners
from meter_ocr.normalise import normalise
from meter_ocr.pipeline import MeterReader

SAMPLE = sample_frame()
pytestmark = pytest.mark.skipif(
    not SAMPLE.exists(),
    reason="needs tests/data/sample_frame.(png|jpg|jpeg) or METER_OCR_SAMPLE")


def test_sample_frame():
    reader = MeterReader(load_config())
    for kw in (dict(), dict(reference_value=7043.900),
               dict(reference_value=7043.900, reference_age_s=300)):
        reader.reset_cache()
        rd = reader.read(SAMPLE, **kw)
        assert rd.status == "ok" and rd.value == 7043.955, kw
        assert rd.locator == "contour" and not any(d.glare for d in rd.digits), kw
    reader.reset_cache()
    assert reader.read(SAMPLE, reference_value=7050.0).status == "reference_conflict"


def test_sample_contour_corners():
    cfg = load_config()
    cal = load_calibration(cfg)
    q = locate_contour(normalise(SAMPLE).bgr, cfg, cal)
    assert q is not None
    err = np.linalg.norm(order_corners(q) - np.float32(cal.reference_corners), axis=1)
    assert err.max() <= 6.0, err


def test_sample_template_only():
    import dataclasses
    rd = MeterReader(dataclasses.replace(load_config(), locators=("template",))).read(SAMPLE)
    assert rd.status == "ok" and rd.value == 7043.955 and rd.locator == "template"


def test_shipped_glass_range_excludes_dial():
    g = json.loads((DEFAULT_DIR / "glass.json").read_text())
    lr, ao, bo = g["l_ratio"], g["a_offset"], g["b_offset"]
    assert not (lr[0] <= 1 <= lr[1] and ao[0] <= 0 <= ao[1] and bo[0] <= 0 <= bo[1])
    assert g["ring_fraction"] <= 0.30 and g["quad_margin"] is not None
