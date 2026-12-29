import numpy as np

from conftest import split_text
from meter_ocr.classify import SLICES, SegmentClassifier
from meter_ocr.segments import derive_slices


def test_slices_match_derivation():
    assert derive_slices(20, 32, 0.20) == SLICES


def test_digits_and_blank(cfg, cal):
    for d in "0123456789 ":
        sr, p = split_text(d * 7, cfg, cal)
        want = 10 if d == " " else int(d)
        assert (p.argmax(1) == want).all(), d
        assert (p.max(1) >= 0.98).all(), (d, p.max(1))
    for text in ("0123456", "7890123", "9876543"):
        sr, p = split_text(text, cfg, cal)
        assert "".join(str(i) for i in p.argmax(1)) == text
        assert (p.max(1) >= 0.98).all()


def test_other_glyphs(cfg, cal):
    for g in "EC":
        sr, p = split_text(g * 7, cfg, cal)
        assert (p.argmax(1) == 11).all(), g


def test_shape_and_temperature(cfg, cal):
    sr, p = split_text("7043955", cfg, cal)
    assert p.shape == (7, 12)
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    p2 = SegmentClassifier(temperature=2.0).classify(sr.crops)
    assert p2.max(1).max() < p.max(1).min() or (p2.max(1) < p.max(1)).all()
