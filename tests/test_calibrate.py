import json
from pathlib import Path

import meter_ocr
from meter_ocr import synth
from meter_ocr.calibrate import calibrate
from meter_ocr.config import DEFAULT_DIR, load_calibration, load_config


def test_shipped_calibration_loads():
    from conftest import SYNTH_CFG
    for name in ("config.json", "glass.json", "layout.json", "reference.json", "reference.png"):
        assert (SYNTH_CFG.parent / name).exists(), name
    for name in ("config.json", "glass.json", "layout.json", "reference.json", "reference.png"):
        assert (DEFAULT_DIR / name).exists(), name
    cfg = load_config()
    cal = load_calibration(cfg)
    assert cal.channel in "bgr" and cal.n_digits == 7
    assert cal.reference_path.exists() and len(cal.reference_corners) == 4
    assert json.loads((DEFAULT_DIR / "reference.json").read_text())["image"] == "reference.png"


def test_blue_cast_channel(tmp_path):
    fr = synth.render_frame("7043955", blue_cast=True)
    info = calibrate(fr.frame, fr.corners, tmp_path)
    assert info["glass"]["channel"] in ("g", "r")
    assert json.loads((tmp_path / "glass.json").read_text())["channel"] in ("g", "r")


def test_dial_coloured_glass_is_rejected(tmp_path):
    import numpy as np
    import pytest
    fr = synth.render_frame("7043955")
    blank = fr.corners + np.float32([0, 190])       # a patch of bare dial below the strap
    with pytest.raises(ValueError, match="dial colour"):
        calibrate(fr.frame, blank, tmp_path)


def test_calibrate_reports(tmp_path):
    fr = synth.render_frame("7043955")
    info = calibrate(fr.frame, fr.corners, tmp_path)
    g = json.loads((tmp_path / "glass.json").read_text())
    assert info["warnings"] == [] and g["ring_fraction"] <= 0.05
    assert len(g["quad_margin"]) == 4 and max(abs(v) for v in g["quad_margin"]) <= 0.02
    c = json.loads((tmp_path / "config.json").read_text())
    assert c["aspect_range"] == [2.36, 3.34] and 0.3 <= c["contour_ring_max"] <= 0.5
    lr, ao, bo = g["l_ratio"], g["a_offset"], g["b_offset"]
    assert not (lr[0] <= 1 <= lr[1] and ao[0] <= 0 <= ao[1] and bo[0] <= 0 <= bo[1])
