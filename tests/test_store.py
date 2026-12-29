import json
import logging
import os
from collections import namedtuple
from pathlib import Path

import pytest

from meter_ocr.store import MB, Store

F = namedtuple("F", "data ext")
GOOD = {"version": 1, "last_accepted": {"units": 1234500, "value": "1234.500", "wall": 1.7e9,
                                         "time": "2026-01-01T00:00:00Z"}, "counters": {"accepted": 3}}


def mk(tmp_path, **kw):
    kw = {"save_frames": "all", "frames_max_mb": 100, "min_free_mb": 0, "log_max_mb": 50} | kw
    s = Store(tmp_path, **kw)
    return s


def rec(i, decision="accepted", status="ok", minute=0):
    return {"t": f"2026-03-05T12:{minute:02d}:{i % 60:02d}+00:00", "cycle": i, "decision": decision,
            "reading": {"status": status}}


def test_state_round_trip(tmp_path):
    s = mk(tmp_path)
    assert s.load_state() is None
    s.save_state(GOOD)
    assert s.load_state() == GOOD
    assert not list(tmp_path.glob("*.tmp"))
    s.close()


def test_interrupted_write_keeps_old_state(tmp_path, monkeypatch):
    s = mk(tmp_path)
    s.save_state(GOOD)
    new = json.loads(json.dumps(GOOD))
    new["last_accepted"]["units"] = 1234600

    def boom(*a):
        raise OSError("disk gone")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        s.save_state(new)
    monkeypatch.undo()
    assert (tmp_path / "state.json.tmp").exists()
    assert s.load_state() == GOOD
    s.close()


@pytest.mark.parametrize("raw", [
    b'{"version": 1, "last_accepted": {"units": 12', b"\x00\xff garbage", b"[]", b"",
    json.dumps({**GOOD, "version": 2}).encode(),
    json.dumps({**GOOD, "last_accepted": {**GOOD["last_accepted"], "units": "12"}}).encode(),
    json.dumps({**GOOD, "last_accepted": {**GOOD["last_accepted"], "units": 10 ** 7}}).encode(),
    json.dumps({**GOOD, "last_accepted": {**GOOD["last_accepted"], "units": -1}}).encode(),
    json.dumps({"version": 1}).encode(),
])
def test_bad_state_is_quarantined(tmp_path, raw, caplog):
    s = mk(tmp_path)
    (tmp_path / "state.json").write_bytes(raw)
    with caplog.at_level(logging.WARNING):
        assert s.load_state() is None
    assert (tmp_path / "state.json.corrupt").read_bytes() == raw
    assert not (tmp_path / "state.json").exists() and "unusable" in caplog.text
    s.close()


def test_frame_bytes_and_sidecar(tmp_path):
    s = mk(tmp_path)
    data = bytes(range(256)) * 10
    r = rec(7, "pending")
    rel = s.save_frame(F(data, "jpg"), r)
    assert rel == "frames/20260305/120007_7_ok.jpg"
    assert (tmp_path / rel).read_bytes() == data
    assert json.loads((tmp_path / rel).with_suffix(".json").read_text()) == r
    assert s.save_frame(F(data, "jpg"), r) == "frames/20260305/120007_7_ok_1.jpg"   # no overwrite
    s.close()


def test_save_modes(tmp_path):
    for mode, n_acc, n_pen in (("all", 1, 1), ("problem", 0, 1), ("none", 0, 0)):
        s = mk(tmp_path / mode, save_frames=mode)
        assert (s.save_frame(F(b"x", "jpg"), rec(1, "accepted")) is not None) == bool(n_acc)
        assert (s.save_frame(F(b"x", "jpg"), rec(2, "pending")) is not None) == bool(n_pen)
        s.close()


def test_prune_oldest_pairs_first(tmp_path):
    s = mk(tmp_path, frames_max_mb=0.05)          # ~52 kB
    blob = b"a" * 20_000
    names = [s.save_frame(F(blob, "jpg"), rec(i, minute=i)) for i in range(6)]
    s.prune()
    left = sorted(p.name for p in (tmp_path / "frames").rglob("*.jpg"))
    assert left == [Path(n).name for n in names[-2:]]
    assert len(list((tmp_path / "frames").rglob("*.json"))) == 2
    total = sum(p.stat().st_size for p in (tmp_path / "frames").rglob("*") if p.is_file())
    assert total <= 0.05 * MB
    s.close()


def test_prune_removes_empty_day(tmp_path):
    s = mk(tmp_path, frames_max_mb=0)
    s.save_frame(F(b"abc", "jpg"), rec(1))
    s.prune()
    assert list((tmp_path / "frames").iterdir()) == []
    s.close()


def test_jsonl_rotation_is_bounded(tmp_path):
    s = mk(tmp_path, log_max_mb=0.05)             # 5 files of ~10 kB
    for i in range(2000):
        s.log_record({"cycle": i, "pad": "x" * 50})
    s.close()
    files = list((tmp_path / "log").iterdir())
    assert len(files) == 5
    assert sum(f.stat().st_size for f in files) <= 0.05 * MB + 500
    last = (tmp_path / "log" / "reads.jsonl").read_text().splitlines()[-1]
    assert json.loads(last)["cycle"] == 1999


def test_low_free_space_skips_frames_keeps_log(tmp_path, monkeypatch, caplog):
    s = mk(tmp_path, min_free_mb=200)
    Usage = namedtuple("U", "total used free")
    monkeypatch.setattr("shutil.disk_usage", lambda p: Usage(10 * 1024 * MB, 0, 100 * MB))
    with caplog.at_level(logging.WARNING):
        assert s.save_frame(F(b"x", "jpg"), rec(1)) is None
        assert s.save_frame(F(b"x", "jpg"), rec(2)) is None
    assert caplog.text.count("free space") == 1
    s.log_record({"cycle": 1})
    s.close()
    assert not list((tmp_path / "frames").rglob("*.jpg"))
    assert json.loads((tmp_path / "log" / "reads.jsonl").read_text())["cycle"] == 1


def test_health_file(tmp_path):
    s = mk(tmp_path)
    s.touch_health()
    assert (tmp_path / "health").exists()
    s.close()
