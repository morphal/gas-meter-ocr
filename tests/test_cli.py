import json

import cv2

from meter_ocr import synth
from meter_ocr.cli import main
from meter_ocr.config import load_config
from meter_ocr.pipeline import MeterReader
from conftest import SYNTH_CFG


def test_synth_and_read(tmp_path, capsys):
    f = tmp_path / "f.png"
    assert main(["synth", "--value", "7043.955", "--out", str(f)]) == 0
    assert f.exists()
    capsys.readouterr()
    assert main(["read", str(f), "--ref", "7043.900", "--config", str(SYNTH_CFG)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok" and out["value"] == 7043.955 and out["reference_used"] is True


def test_read_garbage(tmp_path, capsys):
    f = tmp_path / "junk.png"
    f.write_bytes(b"not an image")
    assert main(["read", str(f)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "bad_input"


def test_usage_errors(capsys):
    assert main(["read"]) == 1
    assert main(["synth", "--out", "x.png"]) == 1
    assert main(["read", "x.png", "--ref", "-4"]) == 1


def test_calibrate_cli(tmp_path, capsys):
    fr = synth.render_frame("7043955", rot_deg=5, scale=0.9, seed=3)
    img = tmp_path / "cal.png"
    cv2.imwrite(str(img), fr.frame)
    corners = " ".join(f"{x:.1f},{y:.1f}" for x, y in fr.corners[[2, 0, 3, 1]])  # any order
    out = tmp_path / "cal"
    assert main(["calibrate", str(img), "--corners", corners, "--out", str(tmp_path / "x")]) == 0
    assert "default digit layout" in capsys.readouterr().err   # shipped layout is the real meter's
    r = synth.ROW
    layout = f'{r["left"]},{r["right"]},{r["top"]},{r["bottom"]}'
    assert main(["calibrate", str(img), "--corners", corners, "--out", str(out), "--layout", layout,
                 "--digit-width", str(r["digit_width"])]) == 0
    assert "warning" not in capsys.readouterr().err
    for n in ("glass.json", "layout.json", "reference.json", "reference.png", "config.json"):
        assert (out / n).exists()
    reader = MeterReader(load_config(out / "config.json"))
    rd = reader.read(synth.render_frame("7043955", rot_deg=-8, scale=1.1, seed=4).frame)
    assert rd.status == "ok" and rd.value == 7043.955
    rd = reader.read(fr.frame)
    assert rd.value == 7043.955


def test_ref_without_age_warns_on_stderr(tmp_path, capsys):
    """r4 caller contract: a reference without an age gets a one-line warning on stderr; stdout
    stays pure JSON."""
    f = tmp_path / "f.png"
    assert main(["synth", "--value", "7043.955", "--out", str(f)]) == 0
    capsys.readouterr()
    assert main(["read", str(f), "--ref", "7043.900", "--config", str(SYNTH_CFG)]) == 0
    cap = capsys.readouterr()
    lines = [x for x in cap.err.splitlines() if x.strip()]
    assert len(lines) == 1 and lines[0].startswith("warning:") and "--ref-age" in lines[0]
    assert json.loads(cap.out)["status"] == "ok"          # stdout is still just the JSON
    assert cap.out.startswith("{") and cap.out.endswith("}\n")   # nothing before or after it
    # with the age, or without a reference, nothing is printed to stderr
    assert main(["read", str(f), "--ref", "7043.900", "--ref-age", "300", "--config",
                 str(SYNTH_CFG)]) == 0
    assert capsys.readouterr().err == ""
    assert main(["read", str(f), "--config", str(SYNTH_CFG)]) == 0
    assert capsys.readouterr().err == ""


def test_read_help_documents_the_age(capsys):
    import pytest
    with pytest.raises(SystemExit):
        from meter_ocr.cli import _build_parser
        _build_parser().parse_args(["read", "--help"])
    out = capsys.readouterr().out
    assert "--ref-age" in out and "always pass" in out
