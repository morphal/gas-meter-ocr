"""Which readings are accepted (README.md "How a value is accepted").  Pure logic: no I/O, no clock."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

from .decode import feasible_delta, format_value

log = logging.getLogger(__name__)


@dataclass
class Params:
    ref_max_age_s: float = 900.0
    confirm_max_gap_s: float = 300.0
    verify_max_s: float = 21600.0
    contradict_n: int = 5
    contradict_span_s: float = 1800.0


@dataclass
class Decision:
    action: str            # accepted | unchanged | pending | no_value | ref_dropped_conflict
    value_units: int | None
    verified: bool
    note: str = ""


class Pend(NamedTuple):
    units: int
    mono: float
    n: int
    first_mono: float
    wall: float
    verified: bool


class Tracker:
    def __init__(self, cfg, params=None, last_accepted=None):
        self.cfg, self.params = cfg, params or Params()
        self.ref = None            # (units, mono): decoder reference, only ever an accepted value
        self.pending = None        # Pend: newest unconfirmed ok read
        # (units, wall, mono | None); never passed to the decoder, rule K only
        self.last_accepted = (last_accepted[0], last_accepted[1], None) if last_accepted else None
        self.verified_mono = None
        self.events = []
        self.counters = {"accepted": 0, "conflicts": 0, "corrections": 0}

    def _units(self, value):
        return round(value * 10 ** self.cfg.decimals)

    def text(self, units):
        return format_value(units, self.cfg.decimals)[1]

    def _agree(self, a, ta, b, tb):
        return a <= b <= a + feasible_delta(self.cfg, max(0.0, tb - ta))

    def _drop(self, event):
        self.ref = self.pending = self.verified_mono = None
        self.events.append(event)

    def reference(self, mono):
        if self.ref is None:
            return None
        age = max(0.0, mono - self.ref[1])
        if age > self.params.ref_max_age_s:
            self._drop("ref_dropped_stale")
            return None
        vm = self.verified_mono if self.verified_mono is not None else self.ref[1]
        if self.params.verify_max_s > 0 and mono - vm > self.params.verify_max_s:
            self._drop("ref_dropped_unverified")
            return None
        return self.text(self.ref[0]), age

    def _verified(self, r):
        if not r.reference_used:
            return True
        return (r.unconstrained_value is not None
                and self._units(r.unconstrained_value) == self._units(r.value)
                and not any(d.pinned and d.glare for d in r.digits))

    def _contradicts(self, units, mono, wall):
        la = self.last_accepted
        if la is None:
            return False
        age = mono - la[2] if la[2] is not None else wall - la[1]
        return not la[0] <= units <= la[0] + feasible_delta(self.cfg, max(0.0, age))

    def _accept(self, p, v, mono, wall, ver):
        """p was confirmed by the read v (v >= p): publish the older one."""
        if v == p.units:
            self.ref, self.pending = (v, mono), None
            at_mono, at_wall, at_ver = mono, wall, ver
        else:
            self.ref, self.pending = (p.units, p.mono), Pend(v, mono, 1, mono, wall, ver)
            at_mono, at_wall, at_ver = p.mono, p.wall, p.verified
        self.last_accepted = (self.ref[0], at_wall, at_mono)
        if at_ver:
            self.verified_mono = at_mono
        self.counters["accepted"] += 1
        return Decision("accepted", self.ref[0], at_ver)

    def update(self, r, mono, wall):
        if r.status == "reference_conflict":
            self.ref = self.pending = self.verified_mono = None
            self.counters["conflicts"] += 1
            return Decision("ref_dropped_conflict", None, False)
        if r.status != "ok" or r.value is None:
            return Decision("no_value", None, False)
        v, ver, prm = self._units(r.value), self._verified(r), self.params
        p = self.pending
        chain = p is not None and mono - p.mono <= prm.confirm_max_gap_s \
            and self._agree(p.units, p.mono, v, mono)
        if self.ref is not None:
            if not r.reference_used or v < self.ref[0]:
                return Decision("no_value", None, False, "reference not applied")
            if v == self.ref[0]:
                self.ref, self.pending = (v, mono), None
                if ver:
                    self.verified_mono = mono
                self.last_accepted = (v, wall, mono)
                return Decision("unchanged", v, ver)
            if chain:
                return self._accept(p, v, mono, wall, ver)
            self.pending = Pend(v, mono, 1, mono, wall, ver)
            return Decision("pending", None, ver)
        n, first = (p.n + 1, p.first_mono) if chain else (1, mono)
        if n >= 2:
            contra = self._contradicts(p.units, p.mono, p.wall) or self._contradicts(v, mono, wall)
            if contra and not (n >= prm.contradict_n and mono - first >= prm.contradict_span_s):
                self.pending = Pend(v, mono, n, first, wall, ver)
                return Decision("pending", None, ver, "contradicts last accepted value")
            if contra:
                self.counters["corrections"] += 1
                log.warning("accepting %s against last accepted %s after %d reads over %d s",
                            self.text(p.units), self.text(self.last_accepted[0]), n,
                            mono - first)
            d = self._accept(p, v, mono, wall, ver)
            d.note = "correction" if contra else ""
            return d
        self.pending = Pend(v, mono, 1, mono, wall, ver)
        return Decision("pending", None, ver)
