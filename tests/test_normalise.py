import cv2
import numpy as np
import pytest

from meter_ocr import synth
from meter_ocr.normalise import normalise


@pytest.fixture(scope="module")
def frame():
    return synth.render_frame("7043955").frame


def test_bad_input_via_read_meter(reader, tmp_path):
    assert reader.read(b"garbage bytes").status == "bad_input"
    assert reader.read(str(tmp_path / "missing.png")).status == "bad_input"
    assert reader.read(np.zeros((50, 50, 3), np.uint8)).status == "bad_input"


def test_downscale():
    big = synth.render_frame("7043955", frame_size=(1920, 1440), scale=2.0).frame
    n = normalise(big)
    assert max(n.bgr.shape[:2]) == 960 and n.scale == 0.5


def test_trim_white_pad(frame):
    padded = cv2.copyMakeBorder(frame, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    n = normalise(padded)
    assert n.offset_xy == (40, 40) and n.bgr.shape == frame.shape


def test_gray_and_bgra(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert normalise(g).bgr.shape == frame.shape
    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    assert normalise(bgra).bgr.shape == frame.shape


def test_bytes_and_path(frame, tmp_path):
    ok, buf = cv2.imencode(".png", frame)
    assert normalise(buf.tobytes()) is not None
    p = tmp_path / "ü f.png"
    p.write_bytes(buf.tobytes())
    assert normalise(p) is not None
    assert normalise(frame.astype(np.float32)) is None
