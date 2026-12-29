import dataclasses
import os
import statistics
import time

import cv2
import pytest

from meter_ocr import synth
from meter_ocr.pipeline import MeterReader

pytestmark = [
    pytest.mark.perf,
    pytest.mark.skipif(os.environ.get("METER_OCR_SKIP_PERF") == "1",
                       reason="METER_OCR_SKIP_PERF=1"),
]


@pytest.fixture
def one_thread():
    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(prev)


def _median_ms(reader, frame):
    for _ in range(3):
        reader.read(frame)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        rd = reader.read(frame)
        ts.append((time.perf_counter() - t0) * 1000)
        assert rd.status == "ok"
    return statistics.median(ts)


def test_default_locators(cfg, one_thread):
    frame = synth.render_frame("7043955").frame
    ms = _median_ms(MeterReader(cfg), frame)
    print(f"median read time (contour first): {ms:.1f} ms")
    assert ms <= 200


def test_template_only(cfg, one_thread):
    frame = synth.render_frame("7043955").frame
    ms = _median_ms(MeterReader(dataclasses.replace(cfg, locators=("template",))), frame)
    print(f"median read time (template only): {ms:.1f} ms")
    assert ms <= 200
