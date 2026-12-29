import random

import pytest

from conftest import SYNTH_CFG
from meter_ocr.config import load_config
from meter_ocr.decode import feasible_delta
from meter_ocr.tracker import Params, Tracker
from meter_ocr.types import DigitInfo, Reading

CFG = load_config(SYNTH_CFG)


def delta(dt):
    return feasible_delta(CFG, dt)


def ok(units, ref=False, unc=None, glare_pin=False):
    digits = [DigitInfo(6, "0", 0.99, True, True)] if glare_pin else []
    return Reading("ok", value=units / 1000, value_text=f"{units / 1000:.3f}", confidence_pct=99.0,
                   reference_used=ref, digits=digits,
                   unconstrained_value=(units if unc is None else unc) / 1000)


def st(status):
    return Reading(status)


def tr(**kw):
    return Tracker(CFG, Params(**kw))


def feed(t, r, mono, wall=None):
    ref = t.reference(mono)
    if ref is not None and r.status == "ok":
        r.reference_used = True
    return t.update(r, mono, 1e9 + mono if wall is None else wall)


def test_bootstrap_accepts_the_first_of_two():
    t = tr()
    d = feed(t, ok(1234500), 0)
    assert d.action == "pending" and t.last_accepted is None
    d = feed(t, ok(1234550), 60)
    assert (d.action, d.value_units) == ("accepted", 1234500)
    assert t.ref == (1234500, 0) and t.pending.units == 1234550
    assert t.last_accepted[:3] == (1234500, 1e9, 0)
    t = tr()
    feed(t, ok(1234500), 0)
    d = feed(t, ok(1234500), 60)
    assert (d.action, d.value_units) == ("accepted", 1234500) and t.pending is None
    assert t.ref == (1234500, 60)


def test_bootstrap_chain_breaks():
    for second in (1234499, 1234500 + delta(60) + 1):
        t = tr()
        feed(t, ok(1234500), 0)
        d = feed(t, ok(second), 60)
        assert d.action == "pending" and t.counters["accepted"] == 0 and t.pending.n == 1
        d = feed(t, ok(second + 3), 120)
        assert d.value_units == second and d.action == "accepted"


def test_low_confidence_keeps_chain_gap_breaks_it():
    t = tr()
    feed(t, ok(1234500), 0)
    assert feed(t, st("low_confidence"), 60).action == "no_value"
    assert feed(t, st("not_a_reading"), 120).action == "no_value"
    assert feed(t, ok(1234510), 180).action == "accepted"
    t = tr()
    feed(t, ok(1234500), 0)
    assert feed(t, ok(1234500), 301).action == "pending" and t.counters["accepted"] == 0


def test_with_reference_flow():
    t = tr()
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)                         # ref (500, 60)
    assert feed(t, ok(1234500), 120).action == "unchanged"
    assert t.ref == (1234500, 120)
    d = feed(t, ok(1234504), 180)
    assert d.action == "pending" and t.pending.units == 1234504
    assert t.reference(240) == ("1234.500", 120)     # reference and its time unchanged, age grows
    d = feed(t, ok(1234508), 240)                    # confirms 504, 508 becomes pending
    assert (d.action, d.value_units) == ("accepted", 1234504)
    assert t.ref == (1234504, 180) and t.pending.units == 1234508
    assert feed(t, ok(1234508), 300).value_units == 1234508 and t.pending is None


def test_transient_misread_never_accepted():
    t = tr()
    feed(t, ok(1000000), 0)
    feed(t, ok(1000000), 60)
    assert feed(t, ok(1000090), 120).action == "pending"
    d = feed(t, ok(1000000), 180)
    assert d.action == "unchanged" and t.pending is None and t.counters["accepted"] == 1
    assert feed(t, ok(1000090), 240).action == "pending"
    d = feed(t, ok(1000050), 300)                    # between: new pending
    assert d.action == "pending" and t.pending.units == 1000050 and t.counters["accepted"] == 1


def test_misread_high_confirmer_not_accepted():
    t = tr()
    feed(t, ok(1000000), 0)
    feed(t, ok(1000000), 60)
    feed(t, ok(1000010), 120)
    d = feed(t, ok(1000100), 180)                    # confirms 010; 100 is a lone misread
    assert d.value_units == 1000010 and t.pending.units == 1000100
    d = feed(t, ok(1000020), 240)                    # lower than 100: 100 is dropped
    assert d.action == "pending" and t.counters["accepted"] == 2 and t.pending.units == 1000020
    assert t.ref[0] == 1000010


def test_conflict_drops_reference_keeps_last_accepted():
    t = tr()
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)
    d = feed(t, st("reference_conflict"), 120)
    assert d.action == "ref_dropped_conflict" and t.ref is None and t.pending is None
    assert t.counters["conflicts"] == 1 and t.last_accepted[0] == 1234500
    assert t.reference(121) is None
    assert feed(t, ok(1234510), 120).action == "pending"      # rule B again, same frame re-read
    assert feed(t, ok(1234510), 180).action == "accepted"


def test_rule_k_contradiction():
    base = 5000000
    for pair in ((base - 1, base - 1), (base + delta(100) + 5000, base + delta(100) + 5000)):
        t = Tracker(CFG, Params(), last_accepted=(base, 1e9))
        t.events.clear()
        wall = 1e9 + 100
        assert feed(t, ok(pair[0]), 0, wall).action == "pending"
        assert feed(t, ok(pair[1]), 60, wall + 60).action == "pending"
        assert t.counters["accepted"] == 0
        for i in range(2, 5):                                  # n = 3..5 but span < 1800
            d = feed(t, ok(pair[1]), 60 * i, wall + 60 * i)
        assert t.pending.n == 5 and d.action == "pending" and t.counters["accepted"] == 0
        # keep the chain alive until the span is reached
        mono = 240
        while mono - 0 < 1800:
            mono += 60
            d = feed(t, ok(pair[1]), mono, wall + mono)
            assert d.action == "pending" or mono >= 1800
        assert d.action == "accepted" and d.note == "correction"
        assert t.counters["corrections"] == 1 and t.last_accepted[0] == pair[0]
    t = Tracker(CFG, Params(), last_accepted=(base, 1e9))
    feed(t, ok(base + 20), 0, 1e9 + 100)
    assert feed(t, ok(base + 30), 60, 1e9 + 160).action == "accepted"
    assert t.counters["corrections"] == 0


def test_restart_has_no_reference_and_wall_clock_going_back():
    t = Tracker(CFG, Params(), last_accepted=(1234500, 2e9))
    assert t.reference(0) is None and t.reference(1e6) is None
    for i, wall in enumerate((1e9, 1e9 + 60, 1e9 + 120)):    # wall earlier than the saved one
        d = t.update(ok(1234900), 60.0 * i, wall)
        assert d.action == "pending"
    assert t.counters["accepted"] == 0                       # 400 units in 0 s: K blocks it


def test_rule_s_stale_reference():
    t = tr(ref_max_age_s=900)
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)
    assert t.reference(60 + 900)[1] == 900
    assert t.reference(60 + 901) is None
    assert t.events == ["ref_dropped_stale"] and t.ref is None and t.pending is None


def test_rule_v_unverified_reference():
    t = tr(verify_max_s=1000)
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)                         # verified (reference-less), verified_mono = 60
    mono = 60
    for _ in range(16):                              # unverified: pinned digit under glare
        mono += 60
        assert feed(t, ok(1234500, glare_pin=True), mono).action == "unchanged"
    assert t.ref is not None
    assert t.reference(mono + 1) is not None
    mono += 60
    assert t.reference(mono) is None and t.events == ["ref_dropped_unverified"]
    t = tr(verify_max_s=1000)
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)
    for i in range(1, 30):
        feed(t, ok(1234500, glare_pin=(i % 10 != 0)), 60 + 60 * i)
    assert t.events == []                            # a verified read resets the timer
    t = tr(verify_max_s=1000)                        # unconstrained value differs
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)
    feed(t, ok(1234500, unc=1234999), 120)
    assert t.verified_mono == 60
    t = tr(verify_max_s=0)
    feed(t, ok(1234500), 0)
    feed(t, ok(1234500), 60)
    for i in range(1, 200):
        feed(t, ok(1234500, glare_pin=True), 60 + 60 * i)
        assert t.reference(60 + 60 * i) is not None or t.events == ["ref_dropped_stale"]
        if t.events:
            break
    assert "ref_dropped_unverified" not in t.events


def test_reference_text_and_ages():
    t = tr()
    t.ref, t.verified_mono = (1234070, 10.0), 10.0
    assert t.reference(10.0) == ("1234.070", 0.0)
    assert t.reference(5.0)[1] == 0.0                # clock earlier than the reference: age clamped
    t.ref = (7, 0.0)
    assert t.reference(0.0)[0] == "0.007"


@pytest.mark.slow
def test_property_accepted_never_above_truth_never_below_previous():
    rng = random.Random(1234)
    t = Tracker(CFG, Params(verify_max_s=0))
    truth, mono, last = 2_000_000, 0.0, None
    prev_wrong = False
    for step in range(2000):
        dt = 60.0
        mono += dt
        truth += rng.randint(0, int(6000 * dt / 3600))
        ref = t.reference(mono)
        roll = rng.random()
        wrong_ok = False
        if roll < 0.15:
            r = st(rng.choice(["low_confidence", "not_a_reading", "display_not_found",
                               "bad_input"]))
        elif roll < 0.20 and ref is not None:
            r = st("reference_conflict")
        elif roll < 0.35 and not prev_wrong:
            wrong_ok = True
            if ref is not None:
                base = int(float(ref[0]) * 1000)
                r = ok(rng.randint(base, base + delta(ref[1])), ref=True)
            else:
                r = ok(rng.randint(0, 9_999_999))
        else:
            r = ok(truth, ref=ref is not None)
        if r.status == "ok":
            prev_wrong = wrong_ok
        d = t.update(r, mono, 1e9 + mono)
        if d.action == "ref_dropped_conflict":      # the poller re-reads the same frame
            d = t.update(ok(truth), mono, 1e9 + mono)
            prev_wrong = False
        if d.action in ("accepted", "unchanged"):
            assert d.value_units <= truth, (step, d)
            assert last is None or d.value_units >= last, (step, d)
            last = d.value_units
    assert t.counters["accepted"] > 200
