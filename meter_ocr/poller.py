"""Settings (environment) and the polling loop.  Heavy modules are imported in build() only,
so `meter_ocr health` starts without numpy and OpenCV."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .camera import FetchError, _stray_at, redact_url

log = logging.getLogger(__name__)
_SAVE = ("all", "problem", "none")
_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


@dataclass(frozen=True, repr=False)
class Settings:
    camera_url: str
    camera_user: str = ""
    camera_password: str = ""
    tls_verify: bool = True
    interval_s: float = 60.0
    fetch_timeout_s: float = 15.0
    fetch_max_bytes: int = 16 << 20
    mjpeg_skip: int = 1
    data_dir: str = "./data"
    config: str = ""
    save_frames: str = "all"
    frames_max_mb: float = 2000
    min_free_mb: float = 200
    log_max_mb: float = 50
    mqtt_host: str = ""
    mqtt_port: int = 1883
    mqtt_user: str = ""
    mqtt_password: str = ""
    mqtt_tls: bool = False
    mqtt_ca_file: str = ""
    base_topic: str = "meter_ocr/gas"
    ha_prefix: str = "homeassistant"
    device_id: str = "gas_meter"
    device_name: str = "Gas meter"
    ha_state_class: str = "total"
    ref_max_age_s: float = 900.0
    confirm_max_gap_s: float = 300.0
    verify_max_s: float = 21600.0
    contradict_n: int = 5
    contradict_span_s: float = 1800.0
    log_level: str = "INFO"

    def __repr__(self):
        parts = []
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "camera_url":
                v = redact_url(v)
            elif f.name.endswith("password") and v:
                v = "***"
            parts.append(f"{f.name}={v!r}")
        return f"Settings({', '.join(parts)})"

    @classmethod
    def from_env(cls, environ) -> "Settings":
        def get(key):
            return (environ.get(key) or "").strip()

        def num(key, default, lo=None, kind=float, hi=None):
            raw = get(key)
            if not raw:
                return default
            try:
                v = kind(raw)
                ok = math.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{key} is not a valid number")
            return v

        def flag(key, default):
            raw = get(key).lower()
            if not raw:
                return default
            if raw not in ("0", "1", "true", "false"):
                raise ValueError(f"{key} must be 0 or 1")
            return raw in ("1", "true")

        def choice(key, default, allowed):
            raw = get(key) or default
            if raw not in allowed:
                raise ValueError(f"{key} must be one of {', '.join(allowed)}")
            return raw

        def topic(key, default):
            raw = get(key) or default
            if not re.fullmatch(r"[^#+\s]+", raw) or raw.startswith("/") or raw.endswith("/"):
                raise ValueError(f"{key} is not a valid MQTT topic prefix")
            return raw

        url = get("METER_CAMERA_URL")
        if not url:
            raise ValueError("METER_CAMERA_URL is required")
        try:
            u = urlsplit(url)
            ok = u.scheme in ("http", "https") and bool(u.hostname)
            u.port
            if _stray_at(u):
                raise ValueError
        except ValueError:
            ok = False
        if not ok:
            raise ValueError("METER_CAMERA_URL must be an http or https URL without '@' after the "
                             "host (percent-encode special characters in user name and password)")
        tls = flag("METER_MQTT_TLS", False)
        device_id = get("METER_DEVICE_ID") or "gas_meter"
        if not re.fullmatch(r"[a-z0-9_]+", device_id):
            raise ValueError("METER_DEVICE_ID must match [a-z0-9_]+")
        s = cls(
            camera_url=url,
            camera_user=get("METER_CAMERA_USER"),
            camera_password=environ.get("METER_CAMERA_PASSWORD") or "",
            tls_verify=flag("METER_CAMERA_TLS_VERIFY", True),
            interval_s=num("METER_INTERVAL_S", 60.0, 5),
            fetch_timeout_s=num("METER_FETCH_TIMEOUT_S", 15.0, 1),
            fetch_max_bytes=num("METER_FETCH_MAX_BYTES", 16 << 20, 1024, int),
            mjpeg_skip=num("METER_MJPEG_SKIP", 1, 0, int, 50),
            data_dir=get("METER_DATA_DIR") or "./data",
            config=get("METER_CONFIG"),
            save_frames=choice("METER_SAVE_FRAMES", "all", _SAVE),
            frames_max_mb=num("METER_FRAMES_MAX_MB", 2000, 0),
            min_free_mb=num("METER_MIN_FREE_MB", 200, 0),
            log_max_mb=num("METER_LOG_MAX_MB", 50, 0.01),
            mqtt_host=get("METER_MQTT_HOST"),
            mqtt_port=num("METER_MQTT_PORT", 8883 if tls else 1883, 1, int, 65535),
            mqtt_user=get("METER_MQTT_USER"),
            mqtt_password=environ.get("METER_MQTT_PASSWORD") or "",
            mqtt_tls=tls,
            mqtt_ca_file=get("METER_MQTT_CA_FILE"),
            base_topic=topic("METER_MQTT_BASE_TOPIC", "meter_ocr/gas"),
            ha_prefix=topic("METER_HA_PREFIX", "homeassistant"),
            device_id=device_id,
            device_name=get("METER_DEVICE_NAME") or "Gas meter",
            ha_state_class=choice("METER_HA_STATE_CLASS", "total", ("total", "total_increasing")),
            ref_max_age_s=num("METER_REF_MAX_AGE_S", 900.0, 1),
            confirm_max_gap_s=num("METER_CONFIRM_MAX_GAP_S", 300.0, 1),
            verify_max_s=num("METER_VERIFY_MAX_S", 21600.0, 0),
            contradict_n=num("METER_CONTRADICT_N", 5, 2, int),
            contradict_span_s=num("METER_CONTRADICT_SPAN_S", 1800.0, 0),
            log_level=choice("METER_LOG_LEVEL", "INFO", _LEVELS),
        )
        # A frame that cannot be read must not stop two good frames from confirming each other:
        # they are then up to two intervals plus one slow fetch apart.
        if 2 * s.interval_s + s.fetch_timeout_s > s.confirm_max_gap_s:
            most = (s.confirm_max_gap_s - s.fetch_timeout_s) / 2
            raise ValueError(f"METER_INTERVAL_S must not exceed (METER_CONFIRM_MAX_GAP_S - "
                             f"METER_FETCH_TIMEOUT_S) / 2 = {most:g} s: one unusable frame between "
                             f"two good ones would otherwise break confirmation")
        if s.ref_max_age_s < s.confirm_max_gap_s:
            raise ValueError("METER_REF_MAX_AGE_S must not be below METER_CONFIRM_MAX_GAP_S")
        return s


def load_env_file(path) -> dict:
    """KEY=VALUE lines; blank lines and # comments are skipped; surrounding quotes are removed."""
    out = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ")
        key, eq, val = line.partition("=")
        if not eq or not key.strip():
            raise ValueError(f"{Path(path).name} line {i} is not KEY=VALUE")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[key.strip()] = val
    return out


def _boot_clock():
    """Age source: the wall clock can jump (NTP, boot without RTC), a monotonic clock cannot."""
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_BOOTTIME"):
        return lambda: time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic


def _iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")


class Poller:
    def __init__(self, settings, reader, camera, tracker, store, publisher, mono=None,
                 wall=time.time, state=None, version="unknown", sleep_clock=time.monotonic,
                 exit_fn=os._exit, watchdog_s=None):
        self.s, self.reader, self.camera = settings, reader, camera
        self.tracker, self.store, self.publisher = tracker, store, publisher
        self.mono = mono or _boot_clock()
        self.wall, self.version, self._clock = wall, version, sleep_clock
        self.exit_fn = exit_fn
        self.watchdog_s = watchdog_s if watchdog_s is not None else settings.fetch_timeout_s + 120
        self._cycle_start = None
        self.cycle = 0
        self.last_read_time = None
        self._saved = None            # (units, mono) of the last state write
        self._pending_frame = None    # saved path of the frame that gave tracker.pending
        if state:
            la = state["last_accepted"]
            self._saved = (la["units"], self.mono())
            publisher.publish_value(tracker.text(la["units"]), la["time"])

    def _save_state(self):
        """On every change of the accepted value, otherwise at most every 10 min (SD-card wear)."""
        la, m = self.tracker.last_accepted, self.mono()
        if la is None or self._saved and self._saved[0] == la[0] and m - self._saved[1] < 600:
            return
        self.store.save_state({"version": 1, "last_accepted": {
            "units": la[0], "value": self.tracker.text(la[0]), "wall": la[1], "time": _iso(la[1])},
            "counters": dict(self.tracker.counters)})
        self._saved = (la[0], m)

    def _read(self, rec, data, *ref):
        """None if the reader raised: the cycle still has to keep the frame and report."""
        try:
            return self.reader.read(data, *ref)
        except Exception as e:  # noqa: BLE001
            log.exception("reading failed")
            rec["error"] = f"{type(e).__name__}: {e}"
            return None

    def _rewrite_sidecar(self, rec):
        """save_frame wrote it before the frame's own path was known."""
        (self.store.dir / rec["frame"]).with_suffix(".json").write_text(
            json.dumps(rec, default=str, allow_nan=False), encoding="utf-8")

    def run_once(self) -> dict:
        self.cycle += 1
        tr = self.tracker
        rec = {"t": _iso(self.wall()), "cycle": self.cycle, "fetch": {"ok": False}, "frame": None,
               "ref": None, "ref_age_s": None, "reading": None, "reading_noref": None,
               "decision": "fetch_error", "events": [], "verified": False,
               "accepted_value": None, "accepted_frame": None, "pending": None,
               "mqtt_connected": False, "error": None}
        frame, d, rd = None, None, None
        try:
            frame = self.camera.fetch()
            rec["fetch"] = {"ok": True, "kind": frame.kind, "bytes": len(frame.data),
                            "ms": round(frame.elapsed_s * 1000)}
        except FetchError as e:
            rec["fetch"] = {"ok": False, "error": str(e)}
        if frame is not None:
            m, w = self.mono(), self.wall()
            rec["t"] = _iso(w)
            ref = tr.reference(m)
            if ref:
                rec["ref"], rec["ref_age_s"] = ref[0], round(ref[1], 1)
            held = tr.pending
            rd = self._read(rec, frame.data, *(ref or (None, None)))
            if rd is not None:
                d = tr.update(rd, m, w)
                rec["reading"] = {k: v for k, v in rd.to_dict().items() if k != "artifacts"}
                if d.action == "ref_dropped_conflict":
                    rec["events"].append("ref_dropped_conflict")
                    rd2, d = self._read(rec, frame.data), None
                    if rd2 is not None:
                        d = tr.update(rd2, m, w)
                        rec["reading_noref"] = {k: v for k, v in rd2.to_dict().items()
                                                if k != "artifacts"}
            if d is None:
                rec["decision"] = "read_error"
            else:
                rec["decision"], rec["verified"] = d.action, d.verified
                if d.action in ("accepted", "unchanged"):
                    rec["accepted_value"] = tr.text(d.value_units)
            if tr.pending:
                rec["pending"] = tr.text(tr.pending.units)
            self.last_read_time = rec["t"]
        rec["events"] += tr.events
        tr.events.clear()
        for ev in rec["events"]:
            log.warning("%s", ev)
        rec["mqtt_connected"] = bool(self.publisher.connected)
        # a failing disk must never keep a value from being published
        if frame is not None:
            # after an accept, nothing is pending exactly when the accepted value is this frame's
            current = rec["accepted_value"] is not None and tr.pending is None
            if rec["accepted_value"] is not None and not current:
                rec["accepted_frame"] = self._pending_frame
            rec["frame"] = self._safe("saving frame", self.store.save_frame, frame, rec)
            if current and rec["frame"]:
                rec["accepted_frame"] = rec["frame"]
                self._safe("writing frame record", self._rewrite_sidecar, rec)
            if tr.pending is not held:
                self._pending_frame = rec["frame"]
        self._safe("writing log", self.store.log_record, rec)
        self._safe("saving state", self._save_state)      # retried next cycle while it differs
        if rec["accepted_value"] is not None:
            self.publisher.publish_value(rec["accepted_value"], rec["t"])
        la = tr.last_accepted
        failed = rec["decision"] if rec["decision"] in ("fetch_error", "read_error") else None
        self.publisher.publish_diag({
            "status": failed or rd.status, "decision": rec["decision"],
            "confidence": 0.0 if failed else rd.confidence_pct,
            "last_accepted_time": _iso(la[1]) if la else None,
            "last_read_time": self.last_read_time, "reference": rec["ref"],
            "conflicts": tr.counters["conflicts"], "corrections": tr.counters["corrections"],
            "version": self.version})
        if self.cycle % 60 == 0:
            self._safe("pruning frames", self.store.prune)
        self._safe("writing health file", self.store.touch_health)
        self._say(rec, rd)
        return rec

    @staticmethod
    def _safe(what, fn, *a):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            log.error("%s failed: %s: %s", what, type(e).__name__, e)
            return None

    @staticmethod
    def _say(rec, rd):
        if rec["decision"] in ("fetch_error", "read_error"):
            log.info("%s %s -> %s", rec["decision"], rec["error"] or rec["fetch"].get("error"),
                     rec["decision"])
            return
        line = f"{rd.status} {rd.value_text or '-'} conf {rd.confidence_pct:.1f}"
        if rec["ref"]:
            line += f" ref {rec['ref']} age {rec['ref_age_s']:.0f}s"
        log.info("%s -> %s%s", line, rec["decision"],
                 f" {rec['accepted_value']}" if rec["accepted_value"] else "")

    def _watchdog(self, done: threading.Event):
        """Docker does not restart an unhealthy container, so a hung cycle ends the process."""
        while not done.wait(min(10.0, self.watchdog_s / 4)):
            start = self._cycle_start
            if start is not None and self._clock() - start > self.watchdog_s:
                log.critical("cycle running for more than %d s: exiting", self.watchdog_s)
                self.exit_fn(1)
                return

    def run_forever(self, stop: threading.Event):
        self.publisher.start()
        interval, nxt = self.s.interval_s, self._clock()
        done = threading.Event()
        threading.Thread(target=self._watchdog, args=(done,), daemon=True).start()
        try:
            while not stop.is_set():
                self._cycle_start = self._clock()
                try:
                    self.run_once()
                except Exception:  # noqa: BLE001
                    log.exception("cycle failed")
                self._cycle_start = None
                nxt += interval
                now = self._clock()
                if nxt <= now:      # missed slots are skipped, not replayed
                    nxt += math.ceil((now - nxt) / interval) * interval
                stop.wait(max(0.0, nxt - now))
        finally:
            done.set()
            self.publisher.stop()


def build(settings, *, camera=None, publisher=None, mono=None, wall=time.time):
    """Wire the real components.  Raises ValueError/OSError/RuntimeError with a clear message."""
    from importlib.metadata import PackageNotFoundError, version as pkg_version
    from .camera import Camera
    from .config import load_config
    from .mqtt import NullPublisher, Publisher
    from .pipeline import MeterReader
    from .store import Store
    from .tracker import Params, Tracker
    try:
        ver = pkg_version("meter-ocr")
    except PackageNotFoundError:
        ver = "unknown"
    cfg = load_config(settings.config or None)
    if cfg.rollover:
        raise ValueError("the reader config has rollover: true; the poller assumes a "
                         "non-decreasing counter")
    s = settings
    store = Store(s.data_dir, s.save_frames, s.frames_max_mb, s.min_free_mb, s.log_max_mb)
    state = store.load_state(10 ** cfg.n_digits)
    la = state["last_accepted"] if state else None
    tracker = Tracker(cfg, Params(s.ref_max_age_s, s.confirm_max_gap_s, s.verify_max_s,
                                  s.contradict_n, s.contradict_span_s),
                      (la["units"], la["wall"]) if la else None)
    if camera is None:
        camera = Camera(s.camera_url, s.camera_user or None, s.camera_password or None,
                        tls_verify=s.tls_verify, timeout_s=s.fetch_timeout_s,
                        max_bytes=s.fetch_max_bytes, mjpeg_skip=s.mjpeg_skip)
    if publisher is None:
        publisher = Publisher(s, ver) if s.mqtt_host else NullPublisher()
    store.prune()
    return Poller(s, MeterReader(cfg), camera, tracker, store, publisher, mono, wall, state, ver)
