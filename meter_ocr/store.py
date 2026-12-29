"""State, read log, saved frames and health file under one data directory."""
from __future__ import annotations

import json
import logging
import logging.handlers
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
MB = 1024 * 1024
_n = 0


def _valid_state(d, max_units):
    if not isinstance(d, dict) or d.get("version") != 1:
        return False
    la = d.get("last_accepted")
    if not isinstance(la, dict):
        return False
    u, w = la.get("units"), la.get("wall")
    if isinstance(u, bool) or not isinstance(u, int) or not 0 <= u < max_units:
        return False
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w):
        return False
    return isinstance(la.get("value"), str) and isinstance(la.get("time"), str) \
        and isinstance(d.get("counters", {}), dict)


class Store:
    def __init__(self, data_dir, save_frames="all", frames_max_mb=2000, min_free_mb=200,
                 log_max_mb=50):
        global _n
        self.dir = Path(data_dir)
        self.save_frames, self.frames_max_mb = save_frames, frames_max_mb
        self.min_free_mb = min_free_mb
        self.frames_dir = self.dir / "frames"
        (self.dir / "log").mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(exist_ok=True)
        _n += 1
        self._log = logging.getLogger(f"meter_ocr.reads.{_n}")
        self._log.propagate, self._log.level = False, logging.INFO
        self._handler = logging.handlers.RotatingFileHandler(
            self.dir / "log" / "reads.jsonl", maxBytes=max(1, int(log_max_mb * MB / 5)),
            backupCount=4, encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._log.addHandler(self._handler)
        self._low_space_warned = None

    def close(self):
        self._log.removeHandler(self._handler)
        self._handler.close()

    # --- state
    def load_state(self, max_units=10 ** 7):
        p = self.dir / "state.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as e:
            log.warning("cannot read %s: %s", p.name, type(e).__name__)
            return None
        try:
            d = json.loads(raw.decode("utf-8"))
            good = _valid_state(d, max_units)
        except ValueError:      # includes UnicodeDecodeError
            good = False
        if good:
            return d
        log.warning("%s is unusable: moved to %s.corrupt, starting without it", p.name, p.name)
        try:
            os.replace(p, p.with_name(p.name + ".corrupt"))
        except OSError:
            pass
        return None

    def save_state(self, d):
        p = self.dir / "state.json"
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    # --- read log
    def log_record(self, rec):
        self._log.info(json.dumps(rec, default=str, allow_nan=False))

    # --- frames
    def save_frame(self, frame, rec):
        if self.save_frames == "none" or (self.save_frames == "problem"
                                          and rec.get("decision") in ("accepted", "unchanged")):
            return None
        if shutil.disk_usage(self.dir).free < self.min_free_mb * MB:
            now = time.monotonic()
            if self._low_space_warned is None or now - self._low_space_warned > 3600:
                self._low_space_warned = now
                log.warning("free space below %s MB: frames are not saved", self.min_free_mb)
            return None
        t = datetime.fromisoformat(rec["t"]).astimezone(timezone.utc)
        status = ((rec.get("reading") or {}).get("status") or "none")
        day = self.frames_dir / t.strftime("%Y%m%d")
        day.mkdir(exist_ok=True)
        stem = f"{t:%H%M%S}_{rec['cycle']}_{status}"
        i, path = 0, day / f"{stem}.{frame.ext}"
        while path.exists() or path.with_suffix(".json").exists():
            i += 1
            path = day / f"{stem}_{i}.{frame.ext}"
        path.write_bytes(frame.data)
        path.with_suffix(".json").write_text(json.dumps(rec, default=str, allow_nan=False),
                                             encoding="utf-8")
        return path.relative_to(self.dir).as_posix()

    def prune(self):
        files = sorted((p for p in self.frames_dir.rglob("*") if p.is_file()), key=str)
        groups = {}
        for p in files:
            groups.setdefault(p.with_suffix(""), []).append(p)
        total = sum(p.stat().st_size for p in files)
        limit = self.frames_max_mb * MB
        for stem in sorted(groups, key=str):
            if total <= limit:
                break
            for p in groups[stem]:
                total -= p.stat().st_size
                p.unlink(missing_ok=True)
        for d in sorted(self.frames_dir.iterdir()):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()

    def touch_health(self):
        (self.dir / "health").write_text(str(time.time()), encoding="utf-8")
