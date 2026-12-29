"""Orchestration: MeterReader and read_meter."""
from __future__ import annotations

import dataclasses
import logging
import math

import numpy as np

from .classify import make_classifier
from .config import Config, load_calibration, load_config, validate_config
from .decode import decode, format_value, reference_units
from .locate import (TemplateLocator, build_template, locate_contour, locate_template,
                     order_corners)
from .normalise import normalise
from .rectify import Rectified, rectify, ring_deviation
from .report import Evidence, collect_dataset, write_debug, write_result_only
from .split import split
from .types import Reading

log = logging.getLogger(__name__)


def _quad_gap(a, b):
    """Largest corner distance between two ordered quads, as a fraction of their mean top/bottom
    edge length."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    width = (np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[2] - a[3])
             + np.linalg.norm(b[1] - b[0]) + np.linalg.norm(b[2] - b[3])) / 4
    return float(np.linalg.norm(a - b, axis=1).max() / max(width, 1.0))


class MeterReader:
    """Reads a meter frame.  Holds a corner cache, so it is NOT thread-safe: use one
    instance per thread (or serialise calls)."""

    def __init__(self, config: Config | None = None, classifier=None):
        self.cfg = config if config is not None else load_config()
        validate_config(self.cfg)
        self.cal = load_calibration(self.cfg)
        self.template = build_template(self.cfg, self.cal) if "template" in self.cfg.locators \
            else None
        self._tloc = TemplateLocator(self.cfg, self.template)
        self.classifier = classifier if classifier is not None else make_classifier(self.cfg)
        self._cache = None

    def reset_cache(self):
        self._cache = None

    # locators are thin methods so they can be replaced in tests
    def _locate_contour(self, work):
        return locate_contour(work, self.cfg, self.cal)

    def _locate_template(self, work):
        res = self._tloc(work)
        return None if res is None else res[0]

    def _classify(self, crops):
        fn = getattr(self.classifier, "classify", self.classifier)
        return np.asarray(fn(crops))

    # ------------------------------------------------------------------ decode one canvas
    def _decode_one(self, rect, ref, age):
        sr = split(rect, self.cfg, self.cal)
        probs = self._classify(sr.crops)
        dr = decode(probs, sr.glare.tolist(), ref, age, self.cfg)
        return sr, dr

    def _decode_canvas(self, rect, ref, age):
        sr, dr = self._decode_one(rect, ref, age)
        rot = False
        gray = rect.gray
        if self.cfg.allow_180:
            rect2 = Rectified(np.rot90(rect.gray, 2).copy(), np.rot90(rect.binary, 2).copy(),
                              np.rot90(rect.glare_mask, 2).copy(), rect.H,
                              np.rot90(rect.pre, 2).copy() if rect.pre is not None else None)
            sr2, dr2 = self._decode_one(rect2, ref, age)
            s1 = -math.inf if dr.status == "not_a_reading" else dr.unc_log_score
            s2 = -math.inf if dr2.status == "not_a_reading" else dr2.unc_log_score
            if s2 > s1:
                sr, dr, rot, gray = sr2, dr2, True, rect2.gray
        return sr, dr, rot, gray

    def _to_reading(self, dr, locator):
        cfg = self.cfg
        value = value_text = None
        conf_pct = 0.0
        if dr.status in ("ok", "low_confidence"):
            value, value_text = format_value(dr.v, cfg.decimals)
            conf_pct = min(100.0, round(dr.confidence * 100, 1))
        unc = None if dr.unconstrained_v is None else dr.unconstrained_v / 10 ** cfg.decimals
        return Reading(status=dr.status, value=value, value_text=value_text,
                       confidence_pct=conf_pct, reference_used=dr.reference_used,
                       locator=locator, digits=dr.digits, unconstrained_value=unc)

    @staticmethod
    def _write_only(rd, debug_dir):
        if debug_dir is None:
            return
        try:
            write_result_only(rd, debug_dir)
        except OSError as e:
            log.warning("could not write debug output: %s", e)

    # ------------------------------------------------------------------ main entry
    def read(self, image, reference_value=None, reference_age_s=None, debug_dir=None) -> Reading:
        """Read one frame.  Caller contract: whenever a reference_value is passed, also pass
        reference_age_s (seconds since the reference was read).  Without the age the feasible
        window is the wide default (default_max_delta_m3), a glare-flagged pinned cell is
        only trusted (status ok) when its pinned digit has q >= glare_pin_min_q, and an unglared
        pinned cell is only trusted when its pinned digit has q >= pinned_min_q_noage; otherwise
        the read is capped at low_confidence.  An age is ignored when there is no reference.
        reference_age_s = 0 is an age.

        The reference must be right: with an age, every digit above the age window is taken from
        the reference.  Where such a digit is hidden by glare the reader cannot verify it, so a
        wrong reference (for instance an earlier false accept that the caller persisted) can be
        returned as ok; the next frame without glare on that digit is detected: status
        reference_conflict, no value (measured, docs/design.md "Caller contract").
        Detection is not correction, and preferring the newest ok does not help once a wrong ok
        is persisted.  On reference_conflict drop the reference and re-establish it without one
        (e.g. two agreeing reference-less ok readings).  Persist only ok readings as
        references.  With rollover=True and an age so large that
        the window covers the whole display, the read is made without the reference
        (reference_used False)."""
        cfg = self.cfg
        reference_units(reference_value, reference_age_s, cfg)  # raises ValueError on caller bugs
        ref = reference_value
        if ref is None:
            reference_age_s = None

        nz = normalise(image, cfg.max_long_side)
        if nz is None:
            rd = Reading(status="bad_input")
            self._write_only(rd, debug_dir)
            return rd
        work = nz.bgr

        fallback = None
        tq = {}      # template quad, computed at most once per frame

        def template_quad():
            if "q" not in tq:
                tq["q"] = self._locate_template(work)
            return tq["q"]

        for name in cfg.locators:
            if name == "cached":
                if fallback is not None:
                    continue  # a fresh locator framed the display: do not reuse old corners
                if self._cache is None or self._cache[1] != work.shape[:2]:
                    continue
                corners = self._cache[0]
            elif name == "contour":
                corners = self._locate_contour(work)
            elif name == "template":
                corners = template_quad()
            else:
                raise ValueError(f"unknown locator {name!r}")
            if corners is None:
                continue
            corners = order_corners(corners)
            rect = rectify(work, corners, cfg, self.cal)
            if rect is None:
                continue
            ring = ring_deviation(rect.pre)
            if name == "contour" and ring > cfg.contour_ring_max:
                continue  # wrong quad (e.g. spans the strap): fall through to the next locator
            if name == "cached" and ring - self._cache[5] > cfg.cache_ring_max:
                continue  # the camera moved: the cached quad no longer frames the glass
            sr, dr, rot, gray = self._decode_canvas(rect, ref, reference_age_s)
            reading = self._to_reading(dr, name)
            if name == "cached":
                _, _, c_shear, c_off, c_pitch, _ = self._cache
                if (reading.status != "ok"
                        or abs(sr.shear_deg - c_shear) > cfg.cache_shear_tol
                        or abs(sr.offset_px - c_off) > cfg.cache_offset_tol
                        or abs(sr.pitch_px - c_pitch) > cfg.cache_pitch_tol * c_pitch):
                    continue
            if (name != "cached" and sr.offset_max_px > 0
                    and abs(sr.offset_px) >= sr.offset_max_px
                    and reading.status in ("ok", "low_confidence")):
                # r3 F1: the grid fit ran into its offset bound, so the quad probably cuts off
                # a digit.  Never ok; a contour quad gives way to the next locator.
                reading = dataclasses.replace(reading, status="low_confidence")
                if name == "contour":
                    if fallback is None:
                        fallback = (0, reading, Evidence(work, corners, rect.H, gray, sr, rot, dr))
                    continue
            if (name == "contour" and reading.status == "ok" and cfg.locator_disagree > 0
                    and "template" in cfg.locators):
                # r3 F1: two locators that frame the display differently cannot both be right
                t = template_quad()
                if t is not None and _quad_gap(order_corners(t), corners) > cfg.locator_disagree:
                    reading = dataclasses.replace(reading, status="low_confidence")
                    if fallback is None:
                        fallback = (0, reading, Evidence(work, corners, rect.H, gray, sr, rot, dr))
                    continue
            if (name != "cached"
                    and reading.status in ("not_a_reading", "reference_conflict")):
                # the quad may be misplaced: let the next locator try, keep this as the fallback
                rank = 2 if reading.status == "reference_conflict" else 1
                if fallback is None or rank > fallback[0]:
                    fallback = (rank, reading, Evidence(work, corners, rect.H, gray, sr, rot, dr))
                continue
            if name != "cached" and reading.status == "ok":
                self._cache = (np.asarray(corners, np.float32).copy(), work.shape[:2],
                               sr.shear_deg, sr.offset_px, sr.pitch_px, ring)
            ev = Evidence(work, corners, rect.H, gray, sr, rot, dr)
            try:
                if debug_dir is not None:
                    write_debug(reading, debug_dir, ev, cfg)
                collect_dataset(reading, ev, cfg)
            except OSError as e:
                log.warning("could not write debug/dataset output: %s", e)
            return reading

        if fallback is not None:
            _, reading, ev = fallback
            try:
                if debug_dir is not None:
                    write_debug(reading, debug_dir, ev, cfg)
            except OSError as e:
                log.warning("could not write debug/dataset output: %s", e)
            return reading
        rd = Reading(status="display_not_found")
        self._write_only(rd, debug_dir)
        return rd


_default_reader: MeterReader | None = None


def read_meter(image, reference_value=None, reference_age_s=None, debug_dir=None, *,
               reader: MeterReader | None = None) -> Reading:
    """Read one frame with a shared default MeterReader (see MeterReader.read).

    Caller contract: always pass reference_age_s together with reference_value (seconds since
    the reference was read; 0 is a valid age).  With a reference and no age, the decoder falls
    back to the wide default window and caps glare-pinned reads at low_confidence unless the
    pinned digit is still visible (q >= glare_pin_min_q), and unglared pinned cells whose pinned
    digit has q < pinned_min_q_noage as well.

    The reference must be correct in every digit above the age window.  Under glare the reader
    cannot verify a glare-hidden pinned digit, so a wrong aged reference (e.g. a persisted
    earlier false accept) can be returned as ok; the next frame that is not glared there is
    detected as status reference_conflict (no value).  On reference_conflict the caller must
    drop the reference and re-establish it without one (e.g. two agreeing reference-less ok
    readings); preferring the newest ok does not help once a wrong ok is persisted.  Persist
    only ok readings as references."""
    global _default_reader
    if reader is None:
        if _default_reader is None:
            _default_reader = MeterReader()
        reader = _default_reader
    return reader.read(image, reference_value, reference_age_s, debug_dir)
