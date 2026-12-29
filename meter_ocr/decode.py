"""Stage 6: range-constrained decoding.  Pure numpy, no cv2."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

import numpy as np

from .types import DigitInfo, CLASS_NAMES

BLANK, OTHER = 10, 11
CHUNK = 1 << 18


@dataclass
class DecodeResult:
    status: str
    v: int | None
    confidence: float
    digits: list
    pinned: list
    unconstrained_v: int | None
    reference_used: bool
    n_candidates: int = 0
    n_leading: int = 0          # leading-blank prefix length
    unc_log_score: float = float("-inf")  # sum of log floored max q (orientation score)


def feasible_delta(cfg, age_s) -> int:
    """Width D of the feasible range [R, R + D] in display units."""
    if age_s is None:
        return int(round(cfg.default_max_delta_m3 * 10 ** cfg.decimals))
    age = Fraction(str(age_s))
    d = (Fraction(str(cfg.qmax_m3h)) * 10 ** cfg.decimals * age
         * Fraction(str(cfg.rate_safety)) / 3600)
    return math.ceil(d) + 1


def parse_reference(x) -> Decimal:
    if isinstance(x, bool):
        raise ValueError("reference_value must be a number")
    try:
        ref = Decimal(str(x))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"invalid reference_value {x!r}") from e
    if not ref.is_finite():
        raise ValueError(f"invalid reference_value {x!r}")
    return ref


def reference_units(reference_value, age_s, cfg):
    """Validate and convert a reference; returns integer display units."""
    if reference_value is None:
        return None  # an age without a reference is ignored
    ref = parse_reference(reference_value)
    if age_s is not None and Fraction(str(age_s)) < 0:
        raise ValueError("reference_age_s must be non-negative")
    if ref < 0:
        raise ValueError("reference_value must be non-negative")
    R = int((ref * 10 ** cfg.decimals).to_integral_value(ROUND_HALF_UP))
    if R >= 10 ** cfg.n_digits:
        raise ValueError("reference_value exceeds the display range")
    return R


def _digits_of(v: int, n: int):
    return [(v // 10 ** (n - 1 - i)) % 10 for i in range(n)]


def _int_of(ds) -> int:
    v = 0
    for d in ds:
        v = v * 10 + int(d)
    return v


def _glare_neighbour_weak(q, ds, glare, pinned, cfg):
    """R1: glare bleeds onto the next cell without tripping its own flag.  True when an
    unflagged, unpinned cell next to a flagged one is read with top-class p below the limit."""
    if cfg.glare_neighbour_p <= 0:
        return False
    N = len(ds)
    return any(not glare[i] and not pinned[i] and q[i, ds[i]] < cfg.glare_neighbour_p
               and ((i > 0 and glare[i - 1]) or (i < N - 1 and glare[i + 1]))
               for i in range(N))


def decode(probs, glare, reference_value, reference_age_s, cfg) -> DecodeResult:
    probs = np.asarray(probs, dtype=np.float64)
    N = cfg.n_digits
    M = 10 ** N
    floor = cfg.prob_floor
    glare = [bool(g) for g in glare]
    R = reference_units(reference_value, reference_age_s, cfg)

    # 1. non-reading check
    top = np.argmax(probs, axis=1)

    def not_reading():
        digs = [DigitInfo(i, CLASS_NAMES[int(top[i])],
                          float(probs[i, top[i]]) if np.isfinite(probs[i, top[i]]) else 0.0,
                          False, glare[i])
                for i in range(N)]
        return DecodeResult("not_a_reading", None, 0.0, digs, [False] * N, None, False)

    # r5 F3: a NaN/inf probability poisons every score (best_v would stay at the reference and
    # be echoed as the value), so a classifier that returns one never produces a reading
    if not np.isfinite(probs).all():
        return not_reading()
    # r6: probabilities outside [0, 1] (an unnormalised classifier) make the posterior and the
    # confidence meaningless
    if (probs < -1e-9).any() or (probs > 1 + 1e-9).any():
        return not_reading()
    probs = np.clip(probs, 0.0, 1.0)
    if sum(1 for i in range(N) if not glare[i] and top[i] == OTHER) >= 2:
        return not_reading()
    L = 0
    for i in range(N):
        if glare[i]:
            continue
        if top[i] == BLANK:
            L = i + 1
        else:
            break
    for i in range(L, N):
        if not glare[i] and top[i] == BLANK:
            return not_reading()
    if L > N - cfg.decimals - 1:
        return not_reading()

    # 2. digit probabilities
    q = probs[:, :10].copy()
    for i in range(L):
        q[i, 0] = min(1.0, probs[i, 0] + probs[i, BLANK])
    logq = np.log(np.maximum(q, floor))

    # 3. unconstrained
    u = np.argmax(q, axis=1)
    conf_u = float(np.prod([max(q[i, u[i]], floor) for i in range(N)]))
    ulog = float(sum(math.log(max(q[i, u[i]], floor)) for i in range(N)))
    unc_v = _int_of(u)

    def infos(v, pinned):
        ds = _digits_of(v, N)
        return [DigitInfo(i, str(ds[i]), float(q[i, ds[i]]), bool(pinned[i]), glare[i])
                for i in range(N)]

    # r5 F4: with rollover, a window that covers every display value (D + 1 >= M) holds no
    # information about the value, so the read is made without the reference
    if (R is not None and cfg.rollover
            and feasible_delta(cfg, reference_age_s) >= M - 1):
        R = None

    # 4. no reference
    if R is None:
        conf = min(conf_u, 1.0)
        status = "ok" if conf >= cfg.conf_accept else "low_confidence"
        if status == "ok" and _glare_neighbour_weak(q, _digits_of(unc_v, N), glare,
                                                    [False] * N, cfg):
            status = "low_confidence"
        return DecodeResult(status, unc_v, conf, infos(unc_v, [False] * N), [False] * N,
                            unc_v, False, 1, L, ulog)

    # 5. range
    D = min(feasible_delta(cfg, reference_age_s), M - 1)
    # With rollover D <= M - 2 here (a full wrap was decoded without the reference above), so the
    # window never contains R - 1: a reading just below the reference is never feasible.
    K = D if cfg.rollover else min(D, M - 1 - R)

    # 6. score
    best_S, best_v = -np.inf, R
    lse = -np.inf
    dmin = np.full(N, 99, np.int64)
    dmax = np.full(N, -1, np.int64)
    pows = [10 ** (N - 1 - i) for i in range(N)]
    start = 0
    while start <= K:
        stop = min(K, start + CHUNK - 1)
        k = np.arange(start, stop + 1, dtype=np.int64)
        v = (R + k) % M
        S = np.zeros(len(k), np.float64)
        for i in range(N):
            dg = (v // pows[i]) % 10
            S += logq[i][dg]
            dmin[i] = min(dmin[i], int(dg.min()))
            dmax[i] = max(dmax[i], int(dg.max()))
        j = int(np.argmax(S))
        if S[j] > best_S:
            best_S, best_v = float(S[j]), int(v[j])
        m = float(S.max())
        lse = float(np.logaddexp(lse, m + math.log(float(np.exp(S - m).sum()))))
        start = stop + 1
    conf = min(float(math.exp(best_S - lse)), 1.0)
    pinned = [bool(dmin[i] == dmax[i]) for i in range(N)]
    ncand = K + 1

    # 7. evidence guard (unfloored q)
    ds = _digits_of(best_v, N)
    fail = False
    for i in range(N):
        pr = q[i, ds[i]]
        if pinned[i]:
            if not glare[i]:
                if pr < cfg.pinned_floor:
                    fail = True
                elif (cfg.pinned_contrary and cfg.free_floor > 0
                        and np.delete(q[i], ds[i]).max() >= cfg.free_floor):
                    fail = True  # r3 F4: another digit is as likely as the pinned one
            else:
                # glare exempts only an absence of evidence, never contrary evidence
                other = np.delete(q[i], ds[i]).max()
                if other >= cfg.free_floor:
                    fail = True
        elif pr < cfg.free_floor:
            fail = True
    if fail:
        return DecodeResult("reference_conflict", None, 0.0, infos(best_v, pinned), pinned,
                            unc_v, True, ncand, L, ulog)

    # 8. status
    status = "ok" if conf >= cfg.conf_accept else "low_confidence"
    if cfg.strict_glare_pin and status == "ok":
        Kw = min(int(round(cfg.default_max_delta_m3 * 10 ** cfg.decimals)), M - 1)
        for i in range(N):
            if pinned[i] and glare[i]:
                div = 10 ** (N - 1 - i)
                # (R + Kw >= M needs no clause of its own: M is a multiple of div and R < M,
                # so the quotients above already differ)
                if ((reference_age_s is None and q[i, ds[i]] < cfg.glare_pin_min_q)
                        or R // div != (R + Kw) // div):
                    # pinned only by the narrow range, or by the reference alone with no
                    # visible pinned digit (r4: q < glare_pin_min_q), under glare
                    status = "low_confidence"
    if (status == "ok" and reference_age_s is None and cfg.pinned_min_q_noage > 0
            and any(pinned[i] and not glare[i] and q[i, ds[i]] < cfg.pinned_min_q_noage
                    for i in range(N))):
        # r5 F2: with the wide window the reference pins the high digits; an unglared pinned
        # cell whose pinned digit the image barely supports (blur, a washed segment) is a read
        # that rests on the reference alone
        status = "low_confidence"
    if status == "ok" and cfg.free_min_p > 0 and any(
            not pinned[i] and q[i, ds[i]] < cfg.free_min_p for i in range(N)):
        status = "low_confidence"  # r3 F3: the posterior ignores non-digit mass in free cells
    if status == "ok" and _glare_neighbour_weak(q, ds, glare, pinned, cfg):
        status = "low_confidence"
    return DecodeResult(status, best_v, conf, infos(best_v, pinned), pinned, unc_v, True, ncand, L, ulog)


def format_value(v: int, decimals: int):
    """(value, value_text) for an integer count of display units."""
    return v / 10 ** decimals, f"{v // 10 ** decimals}.{v % 10 ** decimals:0{decimals}d}"
