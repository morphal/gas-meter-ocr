import json
import os
import threading
import time
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import SYNTH_CFG
from fake_camera import FakeCamera
from meter_ocr import synth
from meter_ocr.camera import Camera
from meter_ocr.cli import main
from meter_ocr.mqtt import Publisher
from meter_ocr.poller import Settings, build, load_env_file
from meter_ocr.types import Reading
from test_mqtt import FakeClient, S


@lru_cache(maxsize=None)
def jpeg(value):
    fr = synth.render_frame(synth.text_for_value(value))
    return cv2.imencode(".jpg", fr.frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


class Seq:
    """Camera frames: the next value of the list per request, the last one repeated."""
    def __init__(self, values):
        self.values, self.i = list(values), 0

    def __call__(self):
        v = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return jpeg(v)


class Clock:
    t = 0.0

    def mono(self):
        return self.t

    def wall(self):
        return 1.8e9 + self.t


def env(tmp_path, url, **kw):
    e = {"METER_CAMERA_URL": url, "METER_DATA_DIR": str(tmp_path / "data"),
         "METER_CONFIG": str(SYNTH_CFG)}
    return e | kw


def make(tmp_path, cam, clock, mqtt=False, path="/snapshot", **kw):
    s = Settings.from_env(env(tmp_path, cam.url(path), **kw))
    client = FakeClient()
    pub = None
    if mqtt:
        pub = Publisher(__import__("types").SimpleNamespace(**{**S.__dict__, "mqtt_host": "x"}),
                        "t", client=client)
        pub._on_connect(client, None, {}, 0, None)
    p = build(s, publisher=pub, mono=clock.mono, wall=clock.wall)
    return p, client


def run(p, clock, n, step=60):
    recs = []
    for _ in range(n):
        clock.t += step
        recs.append(p.run_once())
    return recs


def values_sent(client):
    return [pl for t, pl, *_ in client.sent if t == "meter_ocr/gas/value"]


def test_sequence_accepts_older_value_one_cycle_late(tmp_path):
    clock = Clock()
    with FakeCamera(Seq(["1234.500", "1234.500", "1234.504", "1234.508", "1234.508"])) as cam:
        p, client = make(tmp_path, cam, clock, mqtt=True)
        recs = run(p, clock, 5)
    assert [r["decision"] for r in recs] == ["pending", "accepted", "pending", "accepted", "accepted"]
    assert [r["accepted_value"] for r in recs] == [None, "1234.500", None, "1234.504", "1234.508"]
    assert all(r["reading"]["status"] == "ok" for r in recs)
    assert recs[2]["ref"] == "1234.500" and recs[2]["reading"]["reference_used"]
    p.store.close()
    lines = (tmp_path / "data/log/reads.jsonl").read_text().splitlines()
    assert [json.loads(x)["cycle"] for x in lines] == [1, 2, 3, 4, 5]
    frames = sorted((tmp_path / "data/frames").rglob("*.jpg"))
    assert len(frames) == 5 and frames[0].read_bytes() == jpeg("1234.500")
    assert values_sent(client) == ["1234.500", "1234.504", "1234.508"]
    st = json.loads((tmp_path / "data/state.json").read_text())
    assert st["last_accepted"]["units"] == 1234508 and st["last_accepted"]["value"] == "1234.508"
    assert (tmp_path / "data/health").exists()
    diag = [json.loads(pl) for t, pl, *_ in client.sent if t.endswith("/diag")][-1]
    assert diag["status"] == "ok" and diag["decision"] == "accepted" and diag["version"] == "0.2.0"


def test_log_only_mode_same_sequence(tmp_path):
    clock = Clock()
    with FakeCamera(Seq(["1234.500", "1234.500", "1234.504"])) as cam:
        p, _ = make(tmp_path, cam, clock)
        recs = run(p, clock, 3)
    assert [r["decision"] for r in recs] == ["pending", "accepted", "pending"]
    assert p.publisher.connected is False
    p.store.close()


def test_restart_with_consistent_state_accepts_on_second_cycle(tmp_path):
    clock = Clock()
    with FakeCamera(Seq(["1234.500", "1234.500"])) as cam:
        p, _ = make(tmp_path, cam, clock)
        run(p, clock, 2)
        p.store.close()
    assert json.loads((tmp_path / "data/state.json").read_text())["last_accepted"]["units"] == 1234500
    clock.t += 240
    with FakeCamera(Seq(["1234.520", "1234.520", "1234.520"])) as cam:
        p, _ = make(tmp_path, cam, clock)
        recs = run(p, clock, 2)
    assert [r["decision"] for r in recs] == ["pending", "accepted"]
    assert recs[0]["ref"] is None and recs[1]["accepted_value"] == "1234.520"
    assert p.tracker.counters["corrections"] == 0
    p.store.close()


def test_wrong_persisted_state_is_never_a_reference(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/state.json").write_text(json.dumps({
        "version": 1, "counters": {}, "last_accepted": {
            "units": 7234500, "value": "7234.500", "wall": 1.8e9, "time": "2027-01-15T08:00:00+00:00"}}))
    clock = Clock()
    clock.t = 100
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, client = make(tmp_path, cam, clock)
        recs = run(p, clock, 33)
    first = next(i for i, r in enumerate(recs) if r["decision"] == "accepted")
    assert all(r["ref"] is None for r in recs[:first + 1])
    assert recs[first]["accepted_value"] == "1234.500" and first >= 30      # 1800 s span, 5 reads
    assert all(r["decision"] == "pending" for r in recs[:first])
    assert p.tracker.counters["corrections"] == 1
    p.store.close()


def test_camera_down_loop_continues(tmp_path):
    clock = Clock()
    cam = FakeCamera(Seq(["1234.500", "1234.500", "1234.504"])).start()
    p, client = make(tmp_path, cam, clock, mqtt=True, METER_FETCH_TIMEOUT_S="2")
    run(p, clock, 3)
    before = (p.tracker.ref, p.tracker.pending, p.tracker.last_accepted, dict(p.tracker.counters))
    cam.stop()
    os.utime(tmp_path / "data/health", (1, 1))
    recs = run(p, clock, 3)
    assert [r["decision"] for r in recs] == ["fetch_error"] * 3
    assert recs[0]["fetch"]["ok"] is False and recs[0]["fetch"]["error"]
    assert (p.tracker.ref, p.tracker.pending, p.tracker.last_accepted,
            dict(p.tracker.counters)) == before
    assert (tmp_path / "data/health").stat().st_mtime > 1000
    diag = [json.loads(pl) for t, pl, *_ in client.sent if t.endswith("/diag")][-1]
    assert diag["status"] == "fetch_error"
    p.store.close()


def test_non_image_and_tiny_frames(tmp_path):
    clock = Clock()
    tiny = cv2.imencode(".jpg", np.full((80, 100, 3), 128, np.uint8))[1].tobytes()
    with FakeCamera(lambda: tiny) as cam:
        p, _ = make(tmp_path, cam, clock)
        r = run(p, clock, 1)[0]
        assert r["reading"]["status"] == "bad_input" and r["decision"] == "no_value"
        assert (p.tracker.ref, p.tracker.pending, p.tracker.last_accepted) == (None, None, None)
        p.store.close()
    with FakeCamera(lambda: tiny) as cam:
        p, _ = make(tmp_path / "b", cam, clock, path="/html")
        r = run(p, clock, 1)[0]
        assert r["decision"] == "fetch_error" and r["reading"] is None
        assert (p.tracker.ref, p.tracker.pending, p.tracker.last_accepted) == (None, None, None)
        p.store.close()


def test_once_cli_and_health(tmp_path, monkeypatch, capsys):
    with FakeCamera(Seq(["1234.500"])) as cam:
        for k, v in env(tmp_path, cam.url("/snapshot")).items():
            monkeypatch.setenv(k, v)
        assert main(["poll", "--once"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["decision"] == "pending" and out["reading"]["status"] == "ok"
        assert main(["health"]) == 0
        os.utime(tmp_path / "data/health", (1, 1))
        assert main(["health"]) == 1
        monkeypatch.setenv("METER_CAMERA_URL", cam.url("/html"))
        assert main(["poll", "--once"]) == 2
        assert json.loads(capsys.readouterr().out)["decision"] == "fetch_error"
        assert main(["health"]) == 0                      # fetch_error cycles still touch health
        monkeypatch.setenv("METER_CAMERA_URL", cam.url("/snapshot"))
        out_file = tmp_path / "f.jpg"
        assert main(["fetch", "--out", str(out_file)]) == 0
        assert out_file.read_bytes() == jpeg("1234.500")
        assert "snapshot" in capsys.readouterr().out


def test_health_does_not_import_cv2():
    import subprocess
    import sys
    code = ("import os, sys; os.environ['METER_CAMERA_URL']='http://127.0.0.1:1/'; "
            "from meter_ocr.cli import main; main(['health']); "
            "sys.exit(1 if ('cv2' in sys.modules or 'numpy' in sys.modules) else 0)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_run_forever_stops_promptly(tmp_path):
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, client = make(tmp_path, cam, Clock(), mqtt=True)
        p.mono = time.monotonic
        stop = threading.Event()
        t = threading.Thread(target=p.run_forever, args=(stop,))
        t.start()
        for _ in range(100):
            if p.cycle >= 1:
                break
            time.sleep(0.1)
        t0 = time.monotonic()
        stop.set()
        t.join(5)
        assert not t.is_alive() and time.monotonic() - t0 < 2
    assert ("disconnect", (), {}) in client.calls
    assert ("meter_ocr/gas/availability", "offline", 1, True) in client.sent
    p.store.close()


def test_run_forever_survives_cycle_exception(tmp_path):
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, _ = make(tmp_path, cam, Clock(), METER_INTERVAL_S="5")
        calls = []
        p.run_once = lambda: calls.append(1) or (_ for _ in ()).throw(RuntimeError("boom"))
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        p.run_forever(stop)
    assert calls == [1]
    p.store.close()


def test_rollover_config_is_refused(tmp_path):
    cfg = json.loads(SYNTH_CFG.read_text())
    cfg["rollover"] = True
    d = tmp_path / "cal"
    d.mkdir()
    for f in SYNTH_CFG.parent.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    (d / "config.json").write_text(json.dumps(cfg))
    s = Settings.from_env(env(tmp_path, "http://127.0.0.1:1/", METER_CONFIG=str(d / "config.json")))
    with pytest.raises(ValueError, match="rollover"):
        build(s)


@pytest.mark.parametrize("key,val", [
    ("METER_INTERVAL_S", "2"), ("METER_INTERVAL_S", "abc"), ("METER_CAMERA_URL", "ftp://h/x"),
    ("METER_CAMERA_URL", ""), ("METER_SAVE_FRAMES", "some"), ("METER_DEVICE_ID", "Gas Meter"),
    ("METER_HA_STATE_CLASS", "measurement"), ("METER_MQTT_PORT", "70000"),
    ("METER_MQTT_BASE_TOPIC", "a/#"), ("METER_CAMERA_TLS_VERIFY", "maybe")])
def test_bad_settings_name_the_key_not_the_value(key, val):
    e = {"METER_CAMERA_URL": "http://u:topsecret@h/x", key: val}
    with pytest.raises(ValueError) as ei:
        Settings.from_env(e)
    assert key in str(ei.value) and (val not in str(ei.value) or val in key or val == "")
    assert "topsecret" not in str(ei.value)


def test_settings_defaults_repr_and_env_file(tmp_path):
    s = Settings.from_env({"METER_CAMERA_URL": "http://u:topsecret@h:8080/snap?tok=abc123",
                           "METER_CAMERA_PASSWORD": "pw-zzz", "METER_MQTT_PASSWORD": "pw-qqq",
                           "METER_MQTT_TLS": "1"})
    assert (s.interval_s, s.mqtt_port, s.ha_state_class, s.data_dir) == (60.0, 8883, "total", "./data")
    r = repr(s)
    for secret in ("topsecret", "pw-zzz", "pw-qqq", "abc123"):
        assert secret not in r
    f = tmp_path / ".env"
    f.write_text('# c\n\nMETER_CAMERA_URL="http://h/x"\nexport METER_INTERVAL_S=30\n')
    assert load_env_file(f) == {"METER_CAMERA_URL": "http://h/x", "METER_INTERVAL_S": "30"}
    f.write_text("garbage\n")
    with pytest.raises(ValueError):
        load_env_file(f)


def test_interval_and_age_limits():
    base = {"METER_CAMERA_URL": "http://h/x"}
    Settings.from_env(base | {"METER_INTERVAL_S": "142.5"})      # 2 x interval + timeout = 300
    with pytest.raises(ValueError) as ei:
        Settings.from_env(base | {"METER_INTERVAL_S": "143"})
    for part in ("METER_INTERVAL_S", "METER_CONFIRM_MAX_GAP_S", "METER_FETCH_TIMEOUT_S", "142.5"):
        assert part in str(ei.value)
    Settings.from_env(base | {"METER_INTERVAL_S": "300", "METER_CONFIRM_MAX_GAP_S": "615"})
    with pytest.raises(ValueError, match="METER_FETCH_TIMEOUT_S"):
        Settings.from_env(base | {"METER_INTERVAL_S": "300", "METER_CONFIRM_MAX_GAP_S": "600"})
    with pytest.raises(ValueError, match="METER_REF_MAX_AGE_S"):
        Settings.from_env(base | {"METER_REF_MAX_AGE_S": "200"})


@pytest.mark.parametrize("url", ["http://u:pa/ss@h/x", "http://h/x?next=a@b"])
def test_url_with_at_sign_outside_authority(url):
    with pytest.raises(ValueError) as ei:
        Settings.from_env({"METER_CAMERA_URL": url})
    assert "ss@" not in str(ei.value) and "a@b" not in str(ei.value)


def test_disk_errors_do_not_block_publishing(tmp_path, monkeypatch, caplog):
    clock = Clock()
    with FakeCamera(Seq(["1234.500", "1234.500", "1234.504"])) as cam:
        p, client = make(tmp_path, cam, clock, mqtt=True)

        def boom(*a, **k):
            raise OSError("disk full")
        real_save = p.store.save_state
        for name in ("save_frame", "log_record", "touch_health", "prune"):
            monkeypatch.setattr(p.store, name, boom)
        monkeypatch.setattr(p.store, "save_state", boom)
        p.cycle = 59                                  # next cycle prunes too
        recs = run(p, clock, 2)
        assert [r["decision"] for r in recs] == ["pending", "accepted"]
        assert values_sent(client) == ["1234.500"]
        assert any(t.endswith("/diag") for t, *_ in client.sent)
        assert "saving state failed" in caplog.text and "pruning frames failed" in caplog.text
        assert not (tmp_path / "data/state.json").exists()
        monkeypatch.setattr(p.store, "save_state", real_save)
        run(p, clock, 1)                              # state is retried on the next cycle
        assert json.loads((tmp_path / "data/state.json").read_text())["last_accepted"]["units"] >= 1234500
    p.store.close()


def test_seed_value_comes_from_units(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/state.json").write_text(json.dumps({
        "version": 1, "counters": {}, "last_accepted": {
            "units": 1234070, "value": "not a number", "wall": 1.8e9, "time": "2027-01-15T08:00:00+00:00"}}))
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, client = make(tmp_path, cam, Clock(), mqtt=True)
    assert values_sent(client) == ["1234.070"]
    p.store.close()


def test_watchdog_exits_on_hung_cycle(tmp_path):
    with FakeCamera(Seq(["1234.500"])) as cam:
        s = Settings.from_env(env(tmp_path, cam.url("/snapshot")))
        p = build(s)
        p.watchdog_s = 0.4
        exited, release = [], threading.Event()
        p.exit_fn = lambda code: (exited.append(code), release.set())
        p.run_once = lambda: release.wait(10)         # a cycle that hangs
        stop = threading.Event()
        t = threading.Thread(target=p.run_forever, args=(stop,))
        t.start()
        assert release.wait(5) and exited == [1]
        stop.set()
        t.join(5)
        assert not t.is_alive()
    p.store.close()


def test_watchdog_leaves_normal_cycles_alone(tmp_path):
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, _ = make(tmp_path, cam, Clock(), METER_INTERVAL_S="5")
        p.mono = time.monotonic
        exited = []
        p.exit_fn = exited.append
        p.watchdog_s = 30
        stop = threading.Event()
        threading.Timer(1.0, stop.set).start()
        p.run_forever(stop)
    assert exited == []
    p.store.close()


def boom(*a):
    raise RuntimeError("cv2 boom")


def diags(client):
    return [json.loads(pl) for t, pl, *_ in client.sent if t.endswith("/diag")]


def log_lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "data/log/reads.jsonl").read_text().splitlines()]


def test_reader_error_still_keeps_frame_record_diag_and_health(tmp_path, caplog):
    clock = Clock()
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, client = make(tmp_path, cam, clock, mqtt=True)
        run(p, clock, 2)
        tr = p.tracker
        before = (tr.ref, tr.pending, tr.last_accepted, dict(tr.counters))
        p.reader = SimpleNamespace(read=boom)
        os.utime(tmp_path / "data/health", (1, 1))
        r = run(p, clock, 1)[0]
    assert r["decision"] == "read_error" and r["error"] == "RuntimeError: cv2 boom"
    assert r["reading"] is None and r["accepted_value"] is None
    assert (tr.ref, tr.pending, tr.last_accepted, dict(tr.counters)) == before
    assert (tmp_path / "data" / r["frame"]).read_bytes() == jpeg("1234.500")
    assert log_lines(tmp_path)[-1]["error"] == r["error"]
    assert (diags(client)[-1]["status"], diags(client)[-1]["confidence"]) == ("read_error", 0.0)
    assert (tmp_path / "data/health").stat().st_mtime > 1000
    assert "Traceback" in caplog.text
    p.store.close()


def test_failed_reread_after_a_conflict_leaves_the_reference_dropped(tmp_path):
    clock = Clock()
    with FakeCamera(Seq(["1234.500"])) as cam:
        p, client = make(tmp_path, cam, clock, mqtt=True)
        run(p, clock, 2)
        assert p.tracker.ref
        p.reader = SimpleNamespace(
            read=lambda data, *ref: Reading("reference_conflict") if ref else boom())
        r = run(p, clock, 1)[0]
    assert r["decision"] == "read_error" and r["events"] == ["ref_dropped_conflict"]
    assert r["reading"]["status"] == "reference_conflict" and r["reading_noref"] is None
    assert p.tracker.ref is None and p.tracker.counters["conflicts"] == 1
    assert diags(client)[-1]["status"] == "read_error" and r["frame"]
    p.store.close()


def test_accepted_frame_is_the_image_the_value_was_read_in(tmp_path):
    clock = Clock()
    values = ["1234.500", "1234.500", "1234.504", "1234.508", "1234.508", "1234.508"]
    with FakeCamera(Seq(values)) as cam:
        p, _ = make(tmp_path, cam, clock)
        recs = run(p, clock, 6)
    assert [r["decision"] for r in recs] == ["pending", "accepted", "pending", "accepted",
                                             "accepted", "unchanged"]
    frames = [r["frame"] for r in recs]
    assert [r["accepted_frame"] for r in recs] == [None, frames[1], None, frames[2], frames[4],
                                                   frames[5]]
    for r, line in zip(recs, log_lines(tmp_path)):
        side = json.loads((tmp_path / "data" / r["frame"]).with_suffix(".json").read_text())
        assert line["accepted_frame"] == side["accepted_frame"] == r["accepted_frame"]
        if r["accepted_value"]:
            assert (tmp_path / "data" / r["accepted_frame"]).read_bytes() == jpeg(r["accepted_value"])
    p.store.close()


def test_accepted_frame_is_null_when_that_frame_was_not_saved(tmp_path):
    clock = Clock()
    values = ["1234.500", "1234.500", "1234.504", "1234.508", "1234.512"]
    with FakeCamera(Seq(values)) as cam:
        p, _ = make(tmp_path, cam, clock, METER_SAVE_FRAMES="problem")
        recs = run(p, clock, 5)
    assert [r["accepted_value"] for r in recs] == [None, "1234.500", None, "1234.504", "1234.508"]
    assert [r["accepted_frame"] for r in recs] == [None, None, None, recs[2]["frame"], None]
    p.store.close()
