"""Command line: read | calibrate | synth | poll | fetch | health."""
from __future__ import annotations

import argparse
import sys


def _build_parser():
    ap = argparse.ArgumentParser(prog="meter_ocr")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("read")
    r.add_argument("image")
    r.add_argument("--ref", help="last known good reading in m3; always pass --ref-age with it")
    r.add_argument("--ref-age", type=float, metavar="SECONDS",
                   help="seconds since --ref was read (required for best results: without it the "
                        "feasible window is the wide default and glare-pinned digits cap at "
                        "low_confidence)")
    r.add_argument("--debug-dir")
    r.add_argument("--config")
    r.add_argument("--dataset-dir")
    r.add_argument("--allow-180", action="store_true")

    c = sub.add_parser("calibrate")
    c.add_argument("image")
    c.add_argument("--corners", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--layout")
    c.add_argument("--digit-width", type=float)
    c.add_argument("--n-digits", type=int, default=7)

    s = sub.add_parser("synth", help="render a synthetic frame; read it with "
                       "--config tests/data/synth_calibration/config.json")
    s.add_argument("--value")
    s.add_argument("--text", help="exact 7-character display text (overrides --value)")
    s.add_argument("--out", required=True)
    s.add_argument("--rot", type=float, default=0.0)
    s.add_argument("--scale", type=float, default=1.0)
    s.add_argument("--tilt-x", type=float, default=0.0)
    s.add_argument("--tilt-y", type=float, default=0.0)
    s.add_argument("--blur", type=float, default=0.0)
    s.add_argument("--brightness", type=float, default=1.0)
    s.add_argument("--blue-cast", action="store_true")
    s.add_argument("--seed", type=int, default=0)

    for name, help_ in (("poll", "read the camera every METER_INTERVAL_S seconds (settings from the "
                                 "environment) and publish accepted values"),
                        ("fetch", "fetch one frame from the camera into a file"),
                        ("health", "exit 0 if the poller wrote its health file recently")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("--env-file", help="KEY=VALUE file; real environment variables win")
        if name == "poll":
            q.add_argument("--once", action="store_true",
                           help="one cycle, print the record as JSON, exit 0 for ok/low_confidence")
        if name == "fetch":
            q.add_argument("--out", required=True)
    return ap


def _settings(a):
    import os
    from .poller import Settings, load_env_file
    env = load_env_file(a.env_file) if a.env_file else {}
    return Settings.from_env({**env, **os.environ})


def _cmd_poll(a):
    import json
    import logging
    import signal
    import threading
    s = _settings(a)
    logging.basicConfig(stream=sys.stderr if a.once else sys.stdout, level=s.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")
    from .mqtt import NullPublisher
    from .poller import build
    p = build(s, publisher=NullPublisher() if a.once else None)
    try:
        if a.once:
            rec = p.run_once()
            print(json.dumps(rec, indent=2, default=str))
            return 0 if (rec["reading"] or {}).get("status") in ("ok", "low_confidence") else 2
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        p.run_forever(stop)
        return 0
    finally:
        p.store.close()


def _cmd_fetch(a):
    from .camera import Camera, redact_url
    s = _settings(a)
    f = Camera(s.camera_url, s.camera_user or None, s.camera_password or None,
               tls_verify=s.tls_verify, timeout_s=s.fetch_timeout_s, max_bytes=s.fetch_max_bytes,
               mjpeg_skip=s.mjpeg_skip).fetch()
    with open(a.out, "wb") as fh:
        fh.write(f.data)
    print(f"{f.kind} {len(f.data)} bytes {f.content_type or '-'} from {redact_url(s.camera_url)}")
    return 0


def _cmd_health(a):
    import time
    from pathlib import Path
    s = _settings(a)
    limit = 2 * s.interval_s + s.fetch_timeout_s + 30
    try:
        age = time.time() - (Path(s.data_dir) / "health").stat().st_mtime
    except OSError:
        print("unhealthy: no health file", file=sys.stderr)
        return 1
    if age > limit:
        print(f"unhealthy: last cycle {age:.0f} s ago (limit {limit:.0f} s)", file=sys.stderr)
        return 1
    return 0


def _cmd_synth(a):
    import cv2
    from . import synth
    if a.value is None and a.text is None:
        raise ValueError("synth needs --value")
    text = a.text if a.text else synth.text_for_value(a.value)
    fr = synth.render_frame(text, rot_deg=a.rot, scale=a.scale, tilt_x_deg=a.tilt_x,
                            tilt_y_deg=a.tilt_y, blur_sigma=a.blur, brightness=a.brightness,
                            blue_cast=a.blue_cast, seed=a.seed)
    from pathlib import Path
    ext = Path(a.out).suffix or ".png"
    ok, buf = cv2.imencode(ext, fr.frame)
    if not ok:
        raise OSError(f"cannot encode {a.out}")
    buf.tofile(a.out)
    return 0


def _cmd_read(a):
    import dataclasses
    from .config import load_config
    from .pipeline import MeterReader
    cfg = load_config(a.config)
    over = {}
    if a.dataset_dir:
        over["dataset_dir"] = a.dataset_dir
    if a.allow_180:
        over["allow_180"] = True
    if over:
        cfg = dataclasses.replace(cfg, **over)
    if a.ref is not None and a.ref_age is None:
        print("warning: --ref without --ref-age: pass --ref-age (seconds since the reference "
              "was read) for best results", file=sys.stderr)
    rd = MeterReader(cfg).read(a.image, a.ref, a.ref_age, a.debug_dir)
    print(rd.to_json(indent=2))
    return 0 if rd.status in ("ok", "low_confidence") else 2


def _cmd_calibrate(a):
    import json
    from .calibrate import calibrate
    corners = [tuple(float(v) for v in pt.split(",")) for pt in a.corners.split()]
    if len(corners) != 4 or any(len(c) != 2 for c in corners):
        raise ValueError('--corners needs four "x,y" pairs')
    layout = None
    if a.layout:
        layout = tuple(float(v) for v in a.layout.split(","))
        if len(layout) != 4:
            raise ValueError("--layout needs l,r,t,b")
    else:
        print("warning: using the shipped default digit layout; measure the real layout "
              "and pass --layout l,r,t,b (canvas fractions) and --digit-width",
              file=sys.stderr)
    info = calibrate(a.image, corners, a.out, layout=layout, digit_width=a.digit_width,
                     n_digits=a.n_digits)
    for w in info["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    print(json.dumps({"out": str(a.out), "channel": info["channel"],
                      "contour_fit_px": info["contour_fit_px"],
                      "ring_fraction": info["glass"]["ring_fraction"]}, indent=2))
    return 0


def main(argv=None):
    try:
        a = _build_parser().parse_args(argv)
    except SystemExit as e:
        return 1 if e.code else 0
    try:
        if a.cmd == "synth":
            return _cmd_synth(a)
        if a.cmd == "read":
            return _cmd_read(a)
        if a.cmd in ("poll", "fetch", "health"):
            return globals()[f"_cmd_{a.cmd}"](a)
        return _cmd_calibrate(a)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 1
