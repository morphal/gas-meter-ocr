import dataclasses
import math

import numpy as np
import pytest

from meter_ocr.decode import decode, feasible_delta, format_value
from conftest import probs_for

NG = [False] * 7


def ds(res):
    return "".join(d.digit for d in res.digits)


def test_carry(cfg):
    r = decode(probs_for("7044001"), NG, "7043.998", None, cfg)
    assert r.status == "ok" and r.v == 7044001
    assert r.pinned == [True, True, False, False, False, False, False]
    r = decode(probs_for("7044001"), NG, "7043.998", 60, cfg)
    assert r.status == "ok" and r.v == 7044001
    assert r.pinned == [True, True, True, False, False, False, False]


def test_pinned_flat(cfg):
    p = probs_for("?043960")
    r = decode(p, NG, "7043.955", 300, cfg)
    assert r.status == "ok" and r.v == 7043960
    assert r.pinned[:3] == [True, True, True]


def test_pinned_contradicted(cfg):
    # Approved change after review: glare exempts only an absence of evidence, never
    # contrary evidence.
    p = probs_for("1043960")
    g = [True] + [False] * 6
    r = decode(p, g, "7043.955", 300, cfg)
    assert r.status == "reference_conflict" and r.v is None
    r = decode(p, NG, "7043.955", 300, cfg)
    assert r.status == "reference_conflict" and r.v is None
    assert r.confidence == 0.0
    # a washed-out (blank-looking), flat or "other" cell under glare is no evidence
    for look in (" 043960", "?043960", "o043960"):
        r = decode(probs_for(look), g, "7043.955", 300, cfg)
        assert r.status == "ok" and r.v == 7043960, look


def test_below_reference(cfg):
    r = decode(probs_for("7043900"), NG, "7043.955", 300, cfg)
    assert r.status == "reference_conflict"
    assert r.v is None and r.unconstrained_v == 7043900


def test_no_reference_argmax(cfg):
    rng = np.random.default_rng(5)
    rows = []
    while len(rows) < 7:
        v = rng.dirichlet(np.ones(12))
        if np.argmax(v) < 10:
            rows.append(v)
    p = np.array(rows)
    r = decode(p, NG, None, None, cfg)
    am = np.argmax(p[:, :10], axis=1)
    assert r.v == int("".join(map(str, am)))
    assert r.confidence == pytest.approx(float(np.prod(p[np.arange(7), am])))
    assert not any(r.pinned) and r.reference_used is False


def test_feasible_delta(cfg):
    assert feasible_delta(cfg, 300) == 601
    assert feasible_delta(cfg, 0) == 1
    assert feasible_delta(cfg, None) == 10000


def test_pinned_example(cfg):
    r = decode(probs_for("7043955"), NG, "7043.955", 300, cfg)
    assert r.pinned == [True, True, True, False, False, False, False]
    assert r.n_candidates == 602  # R .. R + 601


def test_tie_goes_to_lower(cfg):
    p = probs_for("704????")
    r = decode(p, NG, "7043.955", 300, cfg)
    # uniform free positions: the evidence guard (0.30 floor) rejects it ...
    assert r.status == "reference_conflict"
    assert ds(r) == "7043955"
    # ... and with the floor off, the tie resolves to the lowest value R.
    c2 = dataclasses.replace(cfg, free_floor=0.0)
    r = decode(p, NG, "7043.955", 300, c2)
    assert r.v == 7043955


def test_posterior_stability(cfg):
    c2 = dataclasses.replace(cfg, free_floor=0.0, pinned_floor=0.0)
    p = np.zeros((7, 12))
    p[:, :10] = c2.prob_floor          # every digit probability sits at the floor
    r = decode(p, NG, "0", None, c2)
    assert r.n_candidates == 10001
    assert math.isfinite(r.confidence) and 0 < r.confidence <= 1
    assert r.confidence == pytest.approx(1 / 10001)
    # brute-force check: posterior sums to one
    logq = np.log(np.maximum(p[:, :10], c2.prob_floor))
    S = np.array([sum(logq[i, int(f"{k:07d}"[i])] for i in range(7)) for k in range(10001)])
    lse = S.max() + np.log(np.exp(S - S.max()).sum())
    assert np.exp(S - lse).sum() == pytest.approx(1.0)


def test_non_reading(cfg):
    assert decode(probs_for("70o3o55"), NG, None, None, cfg).status == "not_a_reading"
    assert decode(probs_for("7043 55"), NG, None, None, cfg).status == "not_a_reading"
    r = decode(probs_for("  12345", p=0.995), NG, None, None, cfg)
    assert r.status == "ok" and r.v == 12345
    assert (r.v // 1000, r.v % 1000) == (12, 345)
    assert decode(probs_for("       "), NG, None, None, cfg).status == "not_a_reading"
    g = [False, True] + [False] * 5
    r = decode(probs_for("7 43955"), g, "7043.955", 300, cfg)
    assert r.status == "ok" and r.v == 7043955
    # one 'other' alone is not a non-reading
    assert decode(probs_for("7043o55"), NG, None, None, cfg).status != "not_a_reading"


def test_clamp_and_rollover(cfg):
    r = decode(probs_for("9999995"), NG, "9999.990", 300, cfg)
    assert r.n_candidates == 10 and r.v <= 9999999
    c2 = dataclasses.replace(cfg, rollover=True)
    r = decode(probs_for("0000005"), NG, "9999.990", 300, c2)
    assert r.v == 5 and r.status == "ok"


def test_status_threshold(cfg):
    r = decode(probs_for("7043955", p=0.89 ** (1 / 7)), NG, None, None, cfg)
    assert r.status == "low_confidence" and r.v == 7043955
    r = decode(probs_for("7043955", p=0.91 ** (1 / 7)), NG, None, None, cfg)
    assert r.status == "ok"


def test_value_errors(cfg):
    with pytest.raises(ValueError):
        decode(probs_for("7043955"), NG, "-1", None, cfg)
    with pytest.raises(ValueError):
        decode(probs_for("7043955"), NG, "7043.955", -5, cfg)
    with pytest.raises(ValueError):
        decode(probs_for("7043955"), NG, "10000", None, cfg)


def test_format_value_literals():
    assert format_value(7043955, 3) == (7043.955, "7043.955")
    assert format_value(5, 3) == (0.005, "0.005")
    assert format_value(12345, 3) == (12.345, "12.345")
    assert format_value(9999999, 3) == (9999.999, "9999.999")


def test_free_position_obeys_floor_under_glare(cfg):
    g = [False] * 5 + [True, False]
    r = decode(probs_for("70439?5"), g, "7043.955", 300, cfg)
    assert r.status == "reference_conflict"


def test_blanks_reaching_units_digit(cfg):
    assert decode(probs_for("    345"[:7]), NG, None, None, cfg).status == "not_a_reading"
    assert decode(probs_for("   2345"), NG, None, None, cfg).status != "not_a_reading"


def _brute(p, ref_units, D, cfg):
    q = np.maximum(p[:, :10], cfg.prob_floor)
    vs = np.arange(ref_units, ref_units + D + 1)
    S = np.zeros(len(vs))
    digs = np.stack([(vs // 10 ** (6 - i)) % 10 for i in range(7)])
    for i in range(7):
        S += np.log(q[i][digs[i]])
    lse = S.max() + np.log(np.exp(S - S.max()).sum())
    return vs, S, lse, [len(set(digs[i])) == 1 for i in range(7)]


def test_multi_chunk_matches_brute_force(cfg, monkeypatch):
    import meter_ocr.decode as dm
    monkeypatch.setattr(dm, "CHUNK", 64)
    c2 = dataclasses.replace(cfg, free_floor=0.0, pinned_floor=0.0)
    age = 1800                                  # D = 3601 candidates
    D = feasible_delta(cfg, age)
    p = probs_for("7043960", p=0.55)
    r = decode(p, NG, "7043.955", age, c2)
    vs, S, lse, pinned = _brute(p, 7043955, D, cfg)
    assert r.n_candidates == D + 1
    assert r.v == int(vs[np.argmax(S)])
    assert r.confidence == pytest.approx(float(np.exp(S.max() - lse)), rel=1e-9)
    assert r.pinned == pinned
    # exact ties across chunk boundaries go to the lowest value
    flat = probs_for("704????")
    r = decode(flat, NG, "7043.955", age, c2)
    assert r.v == 7043955
    # random evidence
    rng = np.random.default_rng(11)
    pr = rng.dirichlet(np.ones(12) * 0.5, size=7)
    pr[:, 10:] = 0
    pr /= pr.sum(1, keepdims=True)
    r = decode(pr, NG, "7043.955", age, c2)
    vs, S, lse, pinned = _brute(pr, 7043955, D, cfg)
    assert r.v == int(vs[np.argmax(S)])
    assert r.confidence == pytest.approx(float(np.exp(S.max() - lse)), rel=1e-9)
    assert r.pinned == pinned


def test_invalid_reference_values(cfg):
    for bad in ("abc", "", True, float("nan"), float("inf"), "-inf"):
        with pytest.raises(ValueError):
            decode(probs_for("7043955"), NG, bad, None, cfg)


def test_weak_neighbour_of_glare_cell_is_capped(cfg):
    """R1: glare bleeds onto an unflagged neighbour; a weakly read one cannot give ok."""
    def probs(p3):
        p = probs_for("7049955", p=0.99)
        p[3] = probs_for("9", p=p3)[0]
        return p
    g = [False, False, True, False, False, False, False]
    ref = "7043.000"                                   # cells 0-1 pinned, cell 3 free
    on = decode(probs(0.93), g, ref, None, cfg)
    assert on.status == "low_confidence" and on.v == 7049955 and on.confidence >= cfg.conf_accept
    off = decode(probs(0.93), g, ref, None, dataclasses.replace(cfg, glare_neighbour_p=0.0))
    assert off.status == "ok"
    # a confident neighbour, or a weak cell away from the glare, is not capped
    assert decode(probs(0.96), g, ref, None, cfg).status == "ok"
    assert decode(probs(0.93), [False] * 6 + [True], ref, None, cfg).status == "ok"
    # no reference: same rule
    assert decode(probs(0.96), g, None, None, cfg).status == "ok"
    assert decode(probs(0.93), g, None, None, cfg).status == "low_confidence"


# ---- review r3
def _weak(p3):
    """7049955 with cell 3 (a 9) read at p3, the other cells at 0.999."""
    p = probs_for("7049955", p=0.999)
    p[3] = probs_for("9", p=p3)[0]
    return p


def _mostly_other(digit, p):
    """A cell reading `digit` at p with all the remaining mass on the `other` class."""
    row = np.full(12, 1e-4)
    row[digit] = p
    row[11] = 1 - row[:11].sum()
    return row


def test_r1_no_reference_branch_is_not_vacuous(cfg):
    """Other cells at 0.999: the product stays above conf_accept, so only R1 can cap it."""
    g = [False, False, True, False, False, False, False]
    off = dataclasses.replace(cfg, glare_neighbour_p=0.0)
    r0 = decode(_weak(0.93), g, None, None, off)
    assert r0.status == "ok" and r0.confidence >= cfg.conf_accept
    assert decode(_weak(0.93), g, None, None, cfg).status == "low_confidence"
    assert decode(_weak(0.96), g, None, None, cfg).status == "ok"


def test_r1_glare_cell_to_the_right(cfg):
    ref = "7043.000"
    off = dataclasses.replace(cfg, glare_neighbour_p=0.0)
    for g in ([False, False, True, False, False, False, False],      # glare on the left
              [False, False, False, False, True, False, False]):     # glare on the right
        r = decode(_weak(0.93), g, ref, None, cfg)
        assert r.status == "low_confidence" and r.v == 7049955
        assert decode(_weak(0.93), g, ref, None, off).status == "ok"
    # glare two cells away is not a neighbour
    far = [False, False, False, False, False, True, False]
    assert decode(_weak(0.93), far, ref, None, cfg).status == "ok"


def test_r1_pinned_cell_is_exempt(cfg):
    """A pinned cell next to glare is not capped by R1, however weakly it reads."""
    g = [False, False, True, False, False, False, False]
    p = probs_for("7043955", p=0.999)
    p[1] = probs_for("0", p=0.93)[0]
    r = decode(p, g, "7043.000", None, cfg)
    assert r.pinned == [True, True, False, False, False, False, False]
    assert r.status == "ok"
    p2 = probs_for("7043955", p=0.999)       # the same weakness on a free cell is capped
    p2[3] = probs_for("3", p=0.93)[0]
    assert decode(p2, g, "7043.000", None, cfg).status == "low_confidence"


def test_free_min_p_caps_weak_free_cell(cfg):
    """r3 F3: the posterior ignores non-digit mass, so a weak free cell can still score 0.99."""
    p = probs_for("7043955", p=0.999)
    p[4] = _mostly_other(9, 0.70)
    off = dataclasses.replace(cfg, free_min_p=0.0)
    r = decode(p, NG, "7043.000", None, off)
    assert r.status == "ok" and r.confidence >= 0.95          # the confidence is blind to it
    r = decode(p, NG, "7043.000", None, cfg)
    assert r.status == "low_confidence" and r.v == 7043955
    q = probs_for("7043955", p=0.999)
    q[4] = _mostly_other(9, 0.85)
    assert decode(q, NG, "7043.000", None, cfg).status == "ok"
    # a weak pinned cell is not a free cell
    pp = probs_for("7043955", p=0.999)
    pp[0] = _mostly_other(7, 0.5)
    assert decode(pp, NG, "7043.000", None, cfg).status == "ok"
    # without a reference the product rule already implies p >= conf_accept for every cell
    assert decode(p, NG, None, None, off).status == "low_confidence"


def test_free_min_p_threshold_is_config(cfg):
    p = probs_for("7043955", p=0.999)
    p[4] = _mostly_other(9, 0.75)
    assert decode(p, NG, "7043.000", None, dataclasses.replace(cfg, free_min_p=0.7)).status == "ok"
    assert decode(p, NG, "7043.000", None, dataclasses.replace(cfg, free_min_p=0.8)).status \
        == "low_confidence"


def test_glare_pin_without_age_needs_a_visible_pinned_digit(cfg):
    """r4: without an age, a glare-flagged pinned cell keeps ok only when the image still gives
    its pinned digit q >= glare_pin_min_q; the pin alone (flat cell) is capped."""
    assert cfg.glare_pin_min_q == 0.8
    p = probs_for("4200810", p=0.999)
    g = [False, True, False, False, False, False, False]
    flat = p.copy()
    flat[1] = 1 / 12                                    # the washed cell shows nothing
    r = decode(flat, g, "4200.800", None, cfg)
    assert r.pinned[1] and r.status == "low_confidence" and r.v == 4200810
    # the pinned digit is still visible: trusted
    r = decode(p, g, "4200.800", None, cfg)
    assert r.pinned[1] and r.status == "ok" and r.v == 4200810
    # the threshold is exact and comes from the config
    for q, status in ((0.79, "low_confidence"), (0.8, "ok"), (0.81, "ok")):
        w = p.copy()
        w[1] = probs_for("2", p=q)[0]
        assert decode(w, g, "4200.800", None, cfg).status == status, q
    w = p.copy()
    w[1] = probs_for("2", p=0.79)[0]
    assert decode(w, g, "4200.800", None, dataclasses.replace(cfg, glare_pin_min_q=0.7)
                  ).status == "ok"
    assert decode(flat, g, "4200.800", None, dataclasses.replace(cfg, glare_pin_min_q=0.0)
                  ).status == "ok"                      # 0 = off
    assert decode(p, g, "4200.800", None, dataclasses.replace(cfg, glare_pin_min_q=1.1)
                  ).status == "low_confidence"          # > 1 = always cap
    assert decode(flat, g, "4200.800", None, dataclasses.replace(cfg, strict_glare_pin=False)
                  ).status == "ok"
    # with an age the gate does not apply (the narrow-range rule still does, see test_review)
    assert decode(flat, g, "4200.800", 300, cfg).status == "ok"
    # no glare on the pinned cell, or the glare on a free cell: not capped
    nf = p.copy()
    nf[1] = 1 / 12
    assert decode(nf, NG, "4200.800", None, dataclasses.replace(cfg, pinned_min_q_noage=0.0)
                  ).status == "ok"
    assert decode(nf, NG, "4200.800", 300, cfg).status == "ok"
    # (an unglared flat pinned cell is capped by the r5 rule, see the test below)
    assert decode(nf, NG, "4200.800", None, cfg).status == "low_confidence"
    assert decode(p, [False] * 6 + [True], "4200.800", None, cfg).status == "ok"
    # no reference: nothing is pinned
    assert decode(p, g, None, None, cfg).status == "ok"
    # pinned over the whole wide range as well, with an age: the existing rule, not capped
    assert decode(p, [True] + [False] * 6, "4200.800", 300, cfg).status == "ok"


def test_unglared_pinned_cell_with_contrary_evidence_conflicts(cfg):
    """r3 F4: a pinned digit at p 0.03 passes pinned_floor even when another digit has 0.96."""
    p = probs_for("7043955", p=0.999)
    row = np.full(12, 1e-3)
    row[1], row[7] = 0.96, 0.03          # reads '1'; the reference pins '7'
    row[0] = 1 - row[1:].sum() + 0.0
    p[0] = row
    r = decode(p, NG, "7043.000", None, cfg)
    assert r.status == "reference_conflict" and r.v is None
    off = dataclasses.replace(cfg, pinned_contrary=False, pinned_min_q_noage=0.0)  # (r5: q 0.03 < 0.3)
    r = decode(p, NG, "7043.000", None, off)
    assert r.status == "ok" and r.v == 7043955
    # a cell that is merely unsure (no rival above free_floor) still passes
    p[0] = _mostly_other(7, 0.1)
    assert decode(p, NG, "7043.000", None, cfg).v == 7043955


def test_pinned_contrary_threshold_is_free_floor(cfg):
    """r4: a rival at 0.4 (between free_floor 0.3 and 0.6) already fails the guard."""
    p = probs_for("7043955", p=0.999)
    row = np.full(12, 0.01)
    row[1], row[7] = 0.4, 0.5
    row /= row.sum()
    p[0] = row
    assert row[1] >= cfg.free_floor and row[1] < 0.6
    r = decode(p, NG, "7043.000", None, cfg)
    assert r.status == "reference_conflict"
    # the threshold is free_floor, not a constant
    assert decode(p, NG, "7043.000", None, dataclasses.replace(cfg, free_floor=0.5)
                  ).status == "ok"
    row2 = np.full(12, 0.011)
    row2[1], row2[7] = 0.29, 0.6
    p[0] = row2 / row2.sum()
    assert p[0][1] < cfg.free_floor                      # just below the floor: not contrary
    assert decode(p, NG, "7043.000", None, cfg).status == "ok"


def test_rollover_window_is_shorter_than_a_full_wrap(cfg):
    """r4: with rollover and a huge age the window must not cover the value just below the
    reference, or a stale reference would accept a reading that went backwards."""
    c2 = dataclasses.replace(cfg, rollover=True)
    huge = 10 ** 9
    # qmax 6 m3/h x 1.2 safety = 2 display units per second, so D = ceil(2 age) + 1
    last, full = 4999998.5, 4999999
    assert feasible_delta(c2, last) == 10 ** 7 - 2 and feasible_delta(c2, full) == 10 ** 7 - 1
    # window of M - 1 values: R - 1 is the one value left out, a reading of it is not feasible
    r = decode(probs_for("7043954"), NG, "7043.955", last, c2)
    assert r.reference_used and r.n_candidates == 10 ** 7 - 1
    assert r.status != "ok" and r.v != 7043954
    assert decode(probs_for("7043956", p=0.999), NG, "7043.955", last, c2).reference_used
    # r5: a window that covers every display value (D >= M - 1) holds no information, so the
    # read is made without the reference: the argmax, reference_used False, nothing pinned
    r = decode(probs_for("7043954", p=0.999), NG, "7043.955", huge, c2)
    assert r.reference_used is False and r.n_candidates == 1
    assert r.status == "ok" and r.v == 7043954 and not any(r.pinned)
    assert decode(probs_for("7043956", p=0.999), NG, "7043.955", huge, c2).v == 7043956
    r = decode(probs_for("0000005", p=0.999), NG, "9999.990", huge, c2)
    assert r.v == 5 and r.status == "ok" and not r.reference_used
    # the reference-less read has all the reference-less rules: low p is low_confidence ...
    assert decode(probs_for("7043954"), NG, "7043.955", huge, c2).status == "low_confidence"
    # ... a garbled cell is not echoed as the reference, and a wrong reference changes nothing
    assert decode(probs_for("7043954", p=0.999), NG, "123.456", huge, c2).v == 7043954
    # the boundary: the first age with D >= M - 1 is reference-less, the one before is not
    assert decode(probs_for("7043954", p=0.999), NG, "7043.955", full, c2).reference_used is False
    assert decode(probs_for("7043956", p=0.999), NG, "7043.955", last, c2).reference_used
    # without rollover the reference is always used (window clamped at the top)
    assert decode(probs_for("7043954", p=0.999), NG, "7043.955", huge, cfg).reference_used
    # without rollover the window is clamped at the top of the display
    r = decode(probs_for("9999995"), NG, "9999.990", huge, cfg)
    assert r.n_candidates == 10


def test_unglared_pinned_cell_with_weak_support_caps_a_no_age_read(cfg):
    """r5 F2: with no reference_age an unglared pinned cell whose pinned digit has q below
    pinned_min_q_noage caps ok.  A blurred cell can read q 0.1 for the pinned digit with no rival
    above free_floor, which passes pinned_floor and the contrary check."""
    assert cfg.pinned_min_q_noage == 0.3
    p = probs_for("7043955", p=0.999)
    for q, status in ((0.29, "low_confidence"), (0.3, "ok"), (0.31, "ok")):
        w = p.copy()
        w[0] = np.full(12, (1 - q) / 11 * 0.5)
        w[0][7] = q
        w[0][11] += 1 - w[0].sum()                   # the rest is non-digit mass: no rival digit
        r = decode(w, NG, "7043.000", None, cfg)
        assert r.pinned[0] and r.v == 7043955 and r.status == status, (q, r.status)
    w = p.copy()
    w[0] = np.full(12, 0.01)
    w[0][7] = 0.2
    w[0][11] = 1 - w[0][:11].sum()
    assert decode(w, NG, "7043.000", None, cfg).status == "low_confidence"
    # the threshold is config (0 = off), and an age lifts the rule (the narrow window)
    assert decode(w, NG, "7043.000", None, dataclasses.replace(cfg, pinned_min_q_noage=0.0)
                  ).status == "ok"
    assert decode(w, NG, "7043.000", None, dataclasses.replace(cfg, pinned_min_q_noage=0.15)
                  ).status == "ok"
    assert decode(w, NG, "7043.000", None, dataclasses.replace(cfg, pinned_min_q_noage=0.25)
                  ).status == "low_confidence"
    assert decode(w, NG, "7043.800", 300, cfg).status == "ok"
    # age 0 is an age, not "no age"
    assert decode(w, NG, "7043.954", 0, cfg).status == "ok"
    # a glare-flagged pinned cell is the business of glare_pin_min_q, not of this rule
    g = [True] + [False] * 6
    assert decode(w, g, "7043.000", None, dataclasses.replace(cfg, glare_pin_min_q=0.0)
                  ).status == "ok"
    # a free cell is not a pinned cell (q 0.5 is above free_floor but below the 0.6 set here)
    f = p.copy()
    f[6] = np.full(12, 0.01)
    f[6][5] = 0.5
    f[6][11] = 1 - f[6][:11].sum()
    r = decode(f, NG, "7043.000", None, dataclasses.replace(cfg, free_min_p=0.0, conf_accept=0.2,
                                                           pinned_min_q_noage=0.6))
    assert not r.pinned[6] and r.status == "ok"
    # no reference: nothing is pinned
    assert decode(p, NG, None, None, cfg).status == "ok"


def test_age_zero_is_an_age_not_a_missing_age(cfg):
    """r5: reference_age_s = 0 is falsy but real: window [R, R + 1], no glare-pin gate."""
    assert feasible_delta(cfg, 0) == 1 and feasible_delta(cfg, None) == 10000
    p = probs_for("4200810", p=0.999)
    flat = p.copy()
    flat[1] = 1 / 12
    g = [False, True, False, False, False, False, False]
    assert decode(flat, g, "4200.810", None, cfg).status == "low_confidence"
    r = decode(flat, g, "4200.810", 0, cfg)
    assert r.status == "ok" and r.n_candidates == 2 and r.reference_used
    assert decode(flat, g, "4200.810", 0.0, cfg).n_candidates == 2


def test_two_glare_pinned_cells_each_need_a_visible_pinned_digit(cfg):
    """r5: the gate looks at every glare-flagged pinned cell, not the first one or the best one."""
    p = probs_for("4200810", p=0.999)
    g = [True, True, False, False, False, False, False]      # cells 0 and 1 are pinned
    both = p.copy()
    assert decode(both, g, "4200.800", None, cfg).status == "ok"
    for weak in (0, 1):
        w = p.copy()
        w[weak] = 1 / 12
        r = decode(w, g, "4200.800", None, cfg)
        assert r.pinned[0] and r.pinned[1] and r.status == "low_confidence", weak
    # the weak cell second, the strong cell first: the strong one must not mask it
    w = p.copy()
    w[1] = probs_for("2", p=0.5)[0]
    assert decode(w, g, "4200.800", None, cfg).status == "low_confidence"
    w = p.copy()
    w[0] = probs_for("4", p=0.5)[0]
    assert decode(w, g, "4200.800", None, cfg).status == "low_confidence"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("ref,age", [(None, None), ("7043.955", 300), ("7043.955", None)])
def test_non_finite_probabilities_are_not_a_reading(cfg, bad, ref, age):
    """r5: a NaN in the classifier output used to leave best_v at the reference, which was then
    returned as the value."""
    for pos in (0, 3, 6):
        p = probs_for("7043955", p=0.999)
        p[pos, 4] = bad
        r = decode(p, NG, ref, age, cfg)
        assert r.status == "not_a_reading" and r.v is None and r.confidence == 0.0
        assert all(math.isfinite(d.p) for d in r.digits)
        assert r.reference_used is False
    p = probs_for("7043955", p=0.999)
    p[2] = bad
    assert decode(p, [False, False, True, False, False, False, False], ref, age, cfg
                  ).status == "not_a_reading"
