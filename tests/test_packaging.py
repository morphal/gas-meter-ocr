import fnmatch
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
PYTEST_TABLE = {"pythonpath": ["."], "testpaths": ["tests"],
                "markers": ["slow: slow randomised sweep", "perf: timing checks"]}


def test_help_runs():
    r = subprocess.run([sys.executable, "-m", "meter_ocr", "--help"], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "poll" in r.stdout


def test_pyproject_metadata():
    p = PYPROJECT["project"]
    assert p["name"] == "meter-ocr" and p["requires-python"] == ">=3.11"
    assert p["scripts"]["meter_ocr"] == "meter_ocr.cli:main"
    assert p["scripts"]["meter-ocr"] == "meter_ocr.cli:main"
    ex = p["optional-dependencies"]
    assert {"mqtt", "cnn", "dev"} <= set(ex)
    assert any(d.startswith("paho-mqtt") for d in ex["mqtt"])
    assert any(d.startswith("onnxruntime") for d in ex["cnn"])
    assert PYPROJECT["build-system"]["build-backend"] == "setuptools.build_meta"


def test_pytest_table_unchanged():
    assert PYPROJECT["tool"]["pytest"]["ini_options"] == PYTEST_TABLE


def test_calibration_files_are_package_data():
    globs = PYPROJECT["tool"]["setuptools"]["package-data"]["meter_ocr"]
    files = [f.name for f in (ROOT / "meter_ocr" / "calibration").iterdir() if f.is_file()]
    assert files
    for name in files:
        assert any(fnmatch.fnmatch(name, g.split("/")[-1]) for g in globs), name


def test_readme_reads_with_the_new_calibration_after_calibrate():
    from meter_ocr.cli import _build_parser
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    after = text[text.index("meter_ocr calibrate first.jpg"):].splitlines()
    cmd = next(line for line in after if line.startswith("meter_ocr read "))
    a = _build_parser().parse_args(cmd.split()[1:])
    assert (a.config, a.debug_dir) == ("data/calibration/config.json", "dbg")
