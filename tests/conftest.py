import dataclasses
from pathlib import Path

import numpy as np
import pytest

from meter_ocr.config import load_config


DATA = Path(__file__).parent / "data"
SYNTH_CFG = DATA / "synth_calibration" / "config.json"


def sample_frame():
    import os
    env = os.environ.get("METER_OCR_SAMPLE")
    if env:
        return Path(env)
    for ext in ("png", "jpg", "jpeg"):
        p = DATA / f"sample_frame.{ext}"
        if p.exists():
            return p
    return DATA / "sample_frame.png"


@pytest.fixture(scope="session")
def cfg():
    return dataclasses.replace(load_config(SYNTH_CFG), dataset_dir=None)


@pytest.fixture
def reader(cfg):
    from meter_ocr.pipeline import MeterReader
    return MeterReader(cfg)


def probs_for(text, p=0.97):
    """[N,12] vectors: named class gets p, the rest 1-p spread over the other 11.

    Characters: '0'-'9', ' ' = blank, 'o' = other, '?' = uniform (1/12).
    """
    out = np.zeros((len(text), 12))
    for i, ch in enumerate(text):
        if ch == "?":
            out[i] = 1 / 12
            continue
        k = 10 if ch == " " else 11 if ch == "o" else int(ch)
        out[i] = (1 - p) / 11
        out[i, k] = p
    return out


@pytest.fixture(scope="session")
def cal():
    """Calibration matching the synthetic renderer (independent of shipped files)."""
    from meter_ocr import synth
    from meter_ocr.config import Calibration
    r = synth.ROW
    return Calibration(channel="g", l_ratio=(0, 9), a_offset=(-10, 10), b_offset=(-10, 10),
                       abs_lab_median=(0, 0, 0), n_digits=7, left=r["left"], right=r["right"],
                       top=r["top"], bottom=r["bottom"], pitch=r["pitch"],
                       digit_width=r["digit_width"])


def split_text(text, cfg, cal, **kw):
    """Render a glass canvas, then make_canvas -> split. Returns (SplitResult, classifier probs)."""
    from meter_ocr import synth
    from meter_ocr.rectify import make_canvas
    from meter_ocr.split import split
    from meter_ocr.classify import make_classifier
    canvas = synth.render_lcd_canvas(text, **kw)
    sr = split(make_canvas(canvas, cfg), cfg, cal)
    return sr, make_classifier(cfg).classify(sr.crops)
