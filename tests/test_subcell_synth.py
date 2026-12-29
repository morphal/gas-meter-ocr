"""r4: sub-cell glare (spot / streak) on synthetic frames with random display values.

The real-frame sweep only ever shows 7043.955; here the displayed value is random, so every
digit and its neighbours are exercised.  Every reference mode keeps the true value inside the
feasible range, so a wrong ok is a false accept with a legitimate reference.

Known limit (docs/design.md, "Known limits"): a spot or streak that washes one segment
makes a cell read as another digit at high p, the cell-level glare flags do not see it, and the
decoder has no signal left.  The tests assert measured upper bounds, plus an xfail test for the
goal (no false accepts)."""
import collections
import functools

import numpy as np
import pytest

from conftest import SYNTH_CFG
from meter_ocr import synth
from meter_ocr.augment import band_mask, paint_mask, spot_mask
from meter_ocr.config import load_calibration, load_config
from meter_ocr.pipeline import MeterReader

pytestmark = pytest.mark.slow

# (seed, frames, wrong-ok reads over the four modes, those that had an age (ref300, ref1h)).
# Measured with the shipped decoder, pinned exactly (no slack; r5); wrong ok reads per mode
# (noref / ref300 / ref1h / refwide):
#   seed 33, frames 0-139: 5 / 2 / 2 / 2 (frames 14, 38, 99 spots; 128, 137 bands on cells 5, 6)
#   seed 41, frames 0-91:  3 / 1 / 3 / 1 (frames 15 spot; 24, 90 bands on cells 4-5)
# Seed 32 (frames 0-149: 2 noref, 2 age 1 h) and seed 31 (0) were also drawn.  The numbers are
# not the 0.1% budget of the spec.
CASES = [(33, 140, 11, 4), (41, 92, 8, 4)]
TOTAL_BOUND = 19
AGE_TOTAL_BOUND = 8
MODES = ("noref", "ref300", "ref1h", "refwide")


@functools.lru_cache(maxsize=None)
def _run(seed, n):
    cfg = load_config(SYNTH_CFG)
    reader = MeterReader(cfg)
    cal = load_calibration(cfg)
    rng = np.random.default_rng(seed)
    C = collections.Counter()
    wrong = []
    for i in range(n):
        v = int(rng.integers(1000000, 10 ** 7 - 20000))
        text = f"{v:07d}"
        true = f"{v // 1000}.{v % 1000:03d}"
        kw = dict(rot_deg=float(rng.uniform(-20, 20)), scale=float(rng.uniform(0.7, 1.3)),
                  tilt_x_deg=float(rng.uniform(-15, 15)), tilt_y_deg=float(rng.uniform(-15, 15)),
                  blur_sigma=float(rng.uniform(0, 1.2)), brightness=float(rng.uniform(0.8, 1.2)),
                  seed=5000 + i)
        kind = ("spot", "band")[int(rng.integers(0, 2))]
        fr = synth.render_frame(text, **kw)
        mask, _cells = (spot_mask if kind == "spot" else band_mask)(rng, cal)
        frame = paint_mask(fr.frame, fr.corners, mask, float(rng.uniform(0.2, 1.0)))

        def u(a, b):
            return int(rng.integers(a, b + 1))
        # the draw order is that of the measurement script (an unused "exact" mode included)
        modes = (("noref", {}),
                 ("ref300", dict(reference_value=(v - u(0, 400)) / 1000, reference_age_s=300)),
                 ("ref1h", dict(reference_value=(v - u(0, 3000)) / 1000, reference_age_s=3600)),
                 ("refwide", dict(reference_value=(v - u(0, 400)) / 1000)))
        u(0, 60)
        for mode, k in modes:
            reader.reset_cache()
            rd = reader.read(frame, **k)
            C[(mode, "n")] += 1
            C[(mode, rd.status)] += 1
            if rd.status == "ok" and rd.value_text != true:
                wrong.append((i, kind, mode, true, rd.value_text))
    return wrong, C


@pytest.mark.parametrize("seed,n,bound,age_bound", CASES)
def test_random_value_spot_band_false_accepts_are_bounded(capsys, seed, n, bound, age_bound):
    wrong, C = _run(seed, n)
    with capsys.disabled():
        print()
        for m in MODES:
            print(f"synth spot/band seed {seed} {m:7s} n={C[(m, 'n')]} ok={C[(m, 'ok')]} "
                  f"low={C[(m, 'low_confidence')]} conflict={C[(m, 'reference_conflict')]} "
                  f"wrong={sum(1 for w in wrong if w[2] == m)}")
    assert len(wrong) <= bound, wrong
    assert sum(1 for w in wrong if w[2] in ("ref300", "ref1h")) <= age_bound, wrong
    # the guard is not a blanket refusal: the reads that are right are many
    assert C[("ref300", "ok")] >= 0.3 * C[("ref300", "n")]


def test_random_value_spot_band_total_bounds():
    ws = [w for s, n, _, _ in CASES for w in _run(s, n)[0]]
    assert len(ws) <= TOTAL_BOUND
    assert sum(1 for w in ws if w[2] in ("ref300", "ref1h")) <= AGE_TOTAL_BOUND


@pytest.mark.xfail(strict=False, raises=AssertionError,
                   reason="known limit: sub-cell glare is not detected "
                   "(needs a classifier trained with sub-cell glare)")
def test_random_value_spot_band_has_no_false_accepts_goal():
    ws = [w for s, n, _, _ in CASES for w in _run(s, n)[0]]
    assert not ws, ws
