import numpy as np

from conftest import split_text
from meter_ocr import synth
from meter_ocr.classify import make_classifier
from meter_ocr.rectify import Rectified, make_canvas
from meter_ocr.split import split


def test_shear(cfg, cal):
    sr, _ = split_text("7043955", cfg, cal, slant_deg=8)
    assert abs(sr.shear_deg - 8) <= 1
    sr, _ = split_text("7043955", cfg, cal, slant_deg=0)
    assert abs(sr.shear_deg) <= 1


def test_grid_shift(cfg, cal):
    canvas = np.roll(synth.render_lcd_canvas("7043955"), 6, axis=1)
    sr = split(make_canvas(canvas, cfg), cfg, cal)
    assert abs(sr.offset_px - 6) <= 1.5
    p = make_classifier(cfg).classify(sr.crops)
    assert "".join(str(i) for i in p.argmax(1)) == "7043955"


def test_narrow_digits(cfg, cal):
    sr, p = split_text("1111111", cfg, cal)
    assert abs(sr.offset_px) <= 2
    nominal = cal.pitch * cfg.canvas_size[0]
    assert abs(sr.pitch_px - nominal) / nominal <= 0.02
    assert (p.argmax(1) == 1).all() and (p.max(1) >= 0.9).all()


def test_glare_flag_real_path(cfg, cal):
    W = cfg.canvas_size[0]
    canvas = synth.render_lcd_canvas("7043955")
    x0, x1 = int(cal.left * W + 2 * cal.pitch * W), int(cal.left * W + 3 * cal.pitch * W)
    canvas[:, x0:x1] = 255            # painted before CLAHE, through make_canvas
    sr = split(make_canvas(canvas, cfg), cfg, cal)
    assert sr.glare.tolist() == [False, False, True, False, False, False, False]
    assert abs(sr.shear_deg - 8) <= 1
    p = make_classifier(cfg).classify(sr.crops)
    got = [int(i) for i in p.argmax(1)]
    for i, d in enumerate("7043955"):
        if i != 2:
            assert got[i] == int(d), (i, got)


def test_blank_cell_not_amplified(cfg, cal):
    sr, _ = split_text("70 3955", cfg, cal)
    assert sr.crops[2].mean() > 0.7
