"""Regenerate meter_ocr/calibration/ (the shipped default) from the real sample frame."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meter_ocr.calibrate import calibrate  # noqa: E402
from meter_ocr.config import Config, DEFAULT_DIR  # noqa: E402

FRAME = ROOT / "tests" / "data" / "sample_frame.png"
CORNERS = [(221.7, 164.0), (505.0, 257.3), (486.0, 331.7), (200.7, 236.0)]  # TL TR BR BL
LAYOUT = (0.258, 0.947, 0.12, 0.965)   # left, right, top, bottom (canvas fractions)
DIGIT_WIDTH = 0.72


def main():
    (DEFAULT_DIR / "config.json").write_text(json.dumps(Config().to_dict(), indent=2))
    info = calibrate(FRAME, CORNERS, DEFAULT_DIR, layout=LAYOUT, digit_width=DIGIT_WIDTH)
    for w in info["warnings"]:
        print("warning:", w)
    print("wrote", DEFAULT_DIR, json.dumps(info["glass"]), "fit px", info["contour_fit_px"])


if __name__ == "__main__":
    main()
