"""Generalisation check on the one real frame: random warps with known corners."""
import collections
import functools

import numpy as np
import pytest

from conftest import sample_frame
from meter_ocr.augment import augment
from meter_ocr.config import load_config
from meter_ocr.locate import order_corners
from meter_ocr.normalise import normalise
from meter_ocr.pipeline import MeterReader

SAMPLE = sample_frame()
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not SAMPLE.exists(), reason="needs the real sample frame")]
V = 7043955
TRUE = "7043.955"


def test_augment_is_deterministic_and_keeps_corners():
    cfg = load_config()
    reader = MeterReader(cfg)
    work = normalise(SAMPLE).bgr
    gt = np.float32(reader.cal.reference_corners)
    a = augment(work, gt, reader.cal, np.random.default_rng(7))
    b = augment(work, gt, reader.cal, np.random.default_rng(7))
    assert np.array_equal(a.frame, b.frame) and np.allclose(a.corners, b.corners)
    h, w = a.frame.shape[:2]
    assert a.corners[:, 0].min() >= 8 and a.corners[:, 0].max() <= w - 9
    assert a.corners[:, 1].min() >= 8 and a.corners[:, 1].max() <= h - 9
    assert normalise(a.frame).bgr.shape == a.frame.shape      # the border fill is not trimmed


def test_real_frame_augmentation_sweep(capsys):
    N = 200
    cfg = load_config()
    reader = MeterReader(cfg)
    work = normalise(SAMPLE).bgr
    gt = np.float32(reader.cal.reference_corners)
    rng = np.random.default_rng(2026)
    C = collections.Counter()
    wrong = []
    for i in range(N):
        a = augment(work, gt, reader.cal, rng)
        g = "glare" if a.glare_cells else "clean"
        ref = round((V - rng.uniform(0, 400)) / 1000, 3)
        bad = round((V + rng.uniform(1, 2000)) / 1000, 3)
        wid = np.linalg.norm(a.corners[1] - a.corners[0])
        for name, q in (("contour", reader._locate_contour(a.frame)),
                        ("template", reader._locate_template(a.frame))):
            C[(g, name, "n")] += 1
            if q is not None and np.linalg.norm(order_corners(q) - a.corners, axis=1).max() \
                    <= 0.03 * wid:
                C[(g, name, "good")] += 1
        for mode, kw in (("noref", {}), ("ref300", dict(reference_value=ref, reference_age_s=300)),
                         ("refwide", dict(reference_value=ref)),
                         ("badref", dict(reference_value=bad, reference_age_s=300))):
            reader.reset_cache()
            rd = reader.read(a.frame, **kw)
            C[(g, mode, "n")] += 1
            C[(g, mode, rd.status)] += 1
            C[(g, mode, "by_" + str(rd.locator))] += 1
            if rd.status == "ok" and rd.value_text != TRUE:
                wrong.append((i, mode, rd.value_text, rd.locator, a.params, a.glare_cells))
            if mode == "noref" and g == "clean":
                C["clean_cells"] += len(rd.digits)
                C["clean_flagged"] += sum(d.glare for d in rd.digits)

    def frac(g, mode, key):
        return C[(g, mode, key)] / max(C[(g, mode, "n")], 1)

    with capsys.disabled():
        print()
        for g in ("clean", "glare"):
            for mode in ("noref", "ref300", "refwide", "badref"):
                print(f"real-aug {g:5s} {mode:7s} n={C[(g, mode, 'n')]:3d} "
                      f"located={1 - frac(g, mode, 'display_not_found'):.3f} "
                      f"ok={frac(g, mode, 'ok'):.3f} low={frac(g, mode, 'low_confidence'):.3f} "
                      f"conflict={frac(g, mode, 'reference_conflict'):.3f} "
                      f"nar={frac(g, mode, 'not_a_reading'):.3f} "
                      f"contour={C[(g, mode, 'by_contour')]} template={C[(g, mode, 'by_template')]}")
            for name in ("contour", "template"):
                print(f"real-aug {g:5s} locator {name:8s} corners within 3% of LCD width: "
                      f"{frac(g, name, 'good'):.3f}")
        print(f"real-aug clean cells glare-flagged: {C['clean_flagged']}/{C['clean_cells']}")

    assert not wrong, wrong
    for g in ("clean", "glare"):
        for mode in ("noref", "ref300", "refwide", "badref"):
            assert 1 - frac(g, mode, "display_not_found") >= 0.99, (g, mode)
        assert frac(g, "badref", "ok") == 0
    assert frac("clean", "ref300", "ok") >= 0.95
    # r5 F2 (pinned_min_q_noage 0.3) caps blurred no-age reads: measured 0.947 = 126/133 here (0.93 leaves a two-frame margin), 0.937 on
    # seed 2026 N=300 (0.99 before r5)
    assert frac("clean", "refwide", "ok") >= 0.93
    assert frac("clean", "noref", "ok") >= 0.65
    assert frac("clean", "template", "good") >= 0.97
    assert frac("clean", "contour", "good") >= 0.40
    assert C["clean_flagged"] <= 0.01 * C["clean_cells"]


def test_template_only_glare_bleed_is_not_a_false_accept():
    """R1: seed 2026 frame 37 (glare on cells 0-2, wide reference) bleeds onto the
    unflagged cell 3 and reads 7049.955 at 81-85 (platform dependent) through the template locator."""
    import dataclasses
    cfg = dataclasses.replace(load_config(), locators=("template",))
    reader = MeterReader(cfg)
    work = normalise(SAMPLE).bgr
    gt = np.float32(reader.cal.reference_corners)
    rng = np.random.default_rng(2026)
    for i in range(38):                                   # same draw order as the sweep
        a = augment(work, gt, reader.cal, rng)
        ref = round((V - rng.uniform(0, 400)) / 1000, 3)
        rng.uniform(1, 2000)
    assert i == 37 and a.glare_cells == (0, 1, 2)
    # the later rules (r3 free_min_p, the glare-pin rules, r4 glare_pin_min_q) would also cap
    # it: switch them all off so that the two arms differ in R1 only.  conf_accept 0.7 lets
    # that read through, so the control arm still shows the false accept
    others = dict(free_min_p=0.0, strict_glare_pin=False, glare_pin_min_q=0.0, conf_accept=0.7)
    off = MeterReader(dataclasses.replace(cfg, glare_neighbour_p=0.0, **others))
    rd = off.read(a.frame, reference_value=ref)
    assert rd.status == "ok" and rd.value_text == "7049.955"     # without R1 it is a false accept
    on = MeterReader(dataclasses.replace(cfg, glare_neighbour_p=0.95, **others))
    rd = on.read(a.frame, reference_value=ref)
    assert rd.status == "low_confidence", (rd.status, rd.value_text)   # R1 alone stops it
    rd = reader.read(a.frame, reference_value=ref)
    assert rd.status != "ok" or rd.value_text == TRUE, (rd.status, rd.value_text)


@functools.lru_cache(maxsize=None)
def _spot_band_run(seed, n):
    """n always-glared frames (spot / band), five reference modes each; returns the wrong-ok list
    and the status counters.  Cached: the bound test and the goal test share the reads."""
    reader = MeterReader(load_config())
    work = normalise(SAMPLE).bgr
    gt = np.float32(reader.cal.reference_corners)
    rng = np.random.default_rng(seed)
    C = collections.Counter()
    wrong = []
    for i in range(n):
        a = augment(work, gt, reader.cal, rng, glare_prob=1.0, glare_kinds=("spot", "band"))
        assert a.glare_kind in ("spot", "band") and a.glare_cells
        ref = round((V - rng.uniform(0, 400)) / 1000, 3)
        far = round((V - rng.uniform(1000, 9900)) / 1000, 3)
        bad = round((V + rng.uniform(1, 2000)) / 1000, 3)
        for mode, kw in (
                ("noref", {}), ("ref300", dict(reference_value=ref, reference_age_s=300)),
                ("refwide", dict(reference_value=ref)), ("stale", dict(reference_value=far)),
                ("badref", dict(reference_value=bad, reference_age_s=300))):
            reader.reset_cache()
            rd = reader.read(a.frame, **kw)
            C[(mode, "n")] += 1
            C[(mode, rd.status)] += 1
            if rd.status == "ok" and rd.value_text != TRUE:
                wrong.append((i, mode, rd.value_text, rd.locator, a.glare_kind, a.glare_cells))
    return wrong, C


# (seed, frames, wrong-ok reads).  Measured wrong-ok reads of the shipped decoder, pinned exactly
# (no slack; r5): seed 31: 0 in 40 frames, seed 36: 2 (frame 40 -> 7043.355 from a spot on cell 4,
# noref and stale), seed 37: 3 (frame 122, 7043.959, a spot on cell 6: ref300, refwide, stale).
# Frames 0..n-1 of a seed do not depend on n, so the cases stop just after the known failures.
# The numbers are NOT the 0.1% budget of the spec (see docs/design.md, "Known limits");
# a change that lowers them should lower the pin, one that raises them is a regression.
SPOT_BAND_CASES = [(31, 40, 0), (36, 60, 2), (37, 130, 3)]
SPOT_BAND_TOTAL_BOUND = 5


@pytest.mark.parametrize("seed,n,bound", SPOT_BAND_CASES)
def test_spot_and_band_glare_false_accept_bound(capsys, seed, n, bound):
    """r3 F2 / r4: sub-cell glare (a specular spot, a streak) is invisible to the cell-level glare
    flags, so false accepts remain.  Every frame is glared.  The count is asserted against the
    measured bound for several seeds, not for the one seed that happens to be clean."""
    wrong, C = _spot_band_run(seed, n)
    with capsys.disabled():
        print()
        for mode in ("noref", "ref300", "refwide", "stale", "badref"):
            print(f"real-aug spot/band seed {seed} {mode:7s} n={C[(mode, 'n')]} "
                  f"ok={C[(mode, 'ok')]} low={C[(mode, 'low_confidence')]} "
                  f"conflict={C[(mode, 'reference_conflict')]} nar={C[(mode, 'not_a_reading')]}")
        print(f"real-aug spot/band seed {seed} wrong ok:", wrong)
    assert len(wrong) <= bound, wrong
    assert C[("badref", "ok")] == 0                    # a wrong reference is never accepted here
    assert C[("ref300", "ok")] >= 0.2 * C[("ref300", "n")]       # not a blanket refusal


def test_spot_and_band_glare_total_bound():
    total = sum(len(_spot_band_run(s, n)[0]) for s, n, _ in SPOT_BAND_CASES)
    assert total <= SPOT_BAND_TOTAL_BOUND


@pytest.mark.xfail(strict=False, raises=AssertionError,
                   reason="known limit: a spot washing one segment makes a cell "
                   "read as another digit at p >= 0.94; needs a classifier trained with sub-cell "
                   "glare (docs/design.md, Known limits)")
def test_spot_and_band_glare_has_no_false_accepts_goal():
    wrong = [w for s, n, _ in SPOT_BAND_CASES for w in _spot_band_run(s, n)[0]]
    assert not wrong, wrong
