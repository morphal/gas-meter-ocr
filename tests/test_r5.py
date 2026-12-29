"""Review r5: non-finite classifier output, age 0, JSON without NaN."""
import json
import math

import numpy as np
import pytest

from conftest import SYNTH_CFG
from meter_ocr import synth
from meter_ocr.cli import main
from meter_ocr.pipeline import MeterReader
from meter_ocr.types import DigitInfo, Reading


def _strict_loads(text):
    def refuse(name):
        raise AssertionError(f"non-finite constant {name} in JSON")
    return json.loads(text, parse_constant=refuse)


@pytest.fixture(scope="module")
def frame():
    return synth.render_frame("7043955", seed=11).frame


class _Poison:
    """Wraps the real classifier and puts `bad` into one probability (or all of them)."""

    def __init__(self, inner, bad, pos=None):
        self.inner, self.bad, self.pos = inner, bad, pos

    def classify(self, crops):
        p = np.array(self.inner.classify(crops), np.float64)
        if self.pos is None:
            p[:] = self.bad
        else:
            p[self.pos, 4] = self.bad
        return p


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("pos", [None, 0, 6])
@pytest.mark.parametrize("kw", [{}, dict(reference_value="7043.955", reference_age_s=300),
                                dict(reference_value="7043.955")])
def test_non_finite_classifier_output_is_not_a_reading(cfg, frame, tmp_path, bad, pos, kw):
    """r5 F3: the reference must never be echoed as the value, and the JSON must be valid."""
    base = MeterReader(cfg)
    rd = MeterReader(cfg, classifier=_Poison(base.classifier, bad, pos)).read(
        frame, debug_dir=tmp_path / "d", **kw)
    assert rd.status == "not_a_reading" and rd.value is None and rd.value_text is None
    assert rd.reference_used is False and rd.confidence_pct == 0.0
    out = _strict_loads(rd.to_json(indent=2))
    assert out["value"] is None
    assert all(math.isfinite(d["p"]) for d in out["digits"])
    res = _strict_loads((tmp_path / "d" / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "not_a_reading"


def test_reading_json_never_holds_nan():
    rd = Reading(status="ok", value=float("nan"), confidence_pct=float("inf"),
                 unconstrained_value=float("-inf"),
                 digits=[DigitInfo(0, "1", float("nan"), False, False),
                         DigitInfo(1, "2", float("inf"), True, True)])
    out = _strict_loads(rd.to_json())
    assert out["value"] is None and out["unconstrained_value"] is None
    assert out["confidence_pct"] == 0.0 and [d["p"] for d in out["digits"]] == [0.0, 0.0]
    assert json.loads(json.dumps(rd.to_dict(), allow_nan=False))["status"] == "ok"
    # to_json refuses a NaN that to_dict did not sanitise (here an artifact entry)
    rd.artifacts = {"x": float("nan")}
    with pytest.raises(ValueError):
        rd.to_json()


def test_age_zero_reaches_the_decoder(reader, frame):
    """r5: reference_age_s = 0 is falsy but is an age: the window is [R, R + 1], so six cells are
    pinned; without an age the wide window pins two."""
    rd0 = reader.read(frame, reference_value="7043.955", reference_age_s=0)
    rdn = reader.read(frame, reference_value="7043.955")
    assert rd0.status == "ok" and rd0.value_text == "7043.955"
    assert [d.pinned for d in rd0.digits] == [True] * 6 + [False]
    assert [d.pinned for d in rdn.digits] == [True] * 2 + [False] * 5
    # an age without a reference is ignored, whatever it is
    assert reader.read(frame, reference_age_s=0).reference_used is False


def test_cli_age_zero_is_an_age(tmp_path, capsys, frame):
    import cv2
    f = tmp_path / "f.png"
    cv2.imwrite(str(f), frame)
    assert main(["read", str(f), "--ref", "7043.955", "--ref-age", "0", "--config",
                 str(SYNTH_CFG)]) == 0
    cap = capsys.readouterr()
    assert cap.err == ""                                  # no "--ref without --ref-age" warning
    out = json.loads(cap.out)
    assert out["status"] == "ok" and sum(d["pinned"] for d in out["digits"]) == 6


# ---- review r6 ------------------------------------------------------------------------------

class _Unnormalised:
    """Classifier whose rows are not probabilities: the real ones scaled by `scale`."""

    def __init__(self, inner, scale):
        self.inner, self.scale = inner, scale

    def classify(self, crops):
        return np.array(self.inner.classify(crops), np.float64) * self.scale


@pytest.mark.parametrize("scale", [3.0, 1000.0])
@pytest.mark.parametrize("kw", [{}, dict(reference_value="7043.955", reference_age_s=300),
                                dict(reference_value="7043.955")])
def test_probabilities_above_one_are_not_a_reading(cfg, frame, scale, kw):
    """r6: an unnormalised classifier gave confidence_pct > 100 (and ok)."""
    base = MeterReader(cfg)
    rd = MeterReader(cfg, classifier=_Unnormalised(base.classifier, scale)).read(frame, **kw)
    assert rd.status == "not_a_reading" and rd.value is None
    assert rd.confidence_pct <= 100.0


def test_negative_probability_is_not_a_reading(cfg):
    from meter_ocr.decode import decode
    p = np.full((cfg.n_digits, 12), 0.0)
    p[:, 1] = 1.0
    assert decode(p, [False] * cfg.n_digits, None, None, cfg).status == "ok"
    p[2, 3] = -0.2
    assert decode(p, [False] * cfg.n_digits, None, None, cfg).status == "not_a_reading"


def test_confidence_never_exceeds_one(cfg):
    from meter_ocr.decode import decode
    p = np.full((cfg.n_digits, 12), 0.0)
    p[:, 1] = 1.0
    for ref, age in ((None, None), ("1111.111", 300), ("1111.111", None)):
        r = decode(p, [False] * cfg.n_digits, ref, age, cfg)
        assert 0.0 <= r.confidence <= 1.0


def test_glare_pin_gate_uses_the_pinned_digit_not_the_cell_maximum(cfg):
    """Kills mutant r5rev_gate_uses_cellmax: the pinned digit has q 0.1 while a rival has 0.25;
    with glare_pin_min_q 0.2 the gate must look at the pinned digit's q (0.1 < 0.2) and cap, a
    gate on the cell maximum (0.25) would keep ok."""
    import dataclasses
    from meter_ocr.decode import decode
    c = dataclasses.replace(cfg, glare_pin_min_q=0.2, decimals=3, n_digits=7)
    p = np.full((7, 12), 0.0)
    for i, d in enumerate([5, 0, 0, 0, 0, 0, 0]):
        p[i, d] = 1.0
    p[1, :] = 0.08125                    # eight digits share the rest
    p[1, 0], p[1, 3] = 0.1, 0.25         # pinned digit 0 (q 0.1), rival 3 (0.25)
    p[1, 10:] = 0.0
    glare = [False, True] + [False] * 5
    r = decode(p, glare, "5000.000", None, c)
    assert r.status == "low_confidence" and r.pinned[1] and r.v == 5000000
    ok = decode(p, glare, "5000.000", None, dataclasses.replace(c, glare_pin_min_q=0.05))
    assert ok.status == "ok"
