"""Regenerate tests/data/synth_calibration/ from the synthetic renderer.

Renders a frontal frame of "7043955" (scale 1, no augmentation, seed 0) and calibrates
against the renderer's true corners and true layout.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meter_ocr import synth  # noqa: E402
from meter_ocr.calibrate import calibrate  # noqa: E402
from meter_ocr.config import Config  # noqa: E402

OUT = ROOT / "tests" / "data" / "synth_calibration"


def main():
    import json
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(Config().to_dict(), indent=2))
    fr = synth.render_frame("7043955", seed=0)
    r = synth.ROW
    info = calibrate(fr.frame, fr.corners, OUT,
                     layout=(r["left"], r["right"], r["top"], r["bottom"]),
                     digit_width=r["digit_width"])
    print("wrote", OUT, "channel", info["channel"])


if __name__ == "__main__":
    main()
