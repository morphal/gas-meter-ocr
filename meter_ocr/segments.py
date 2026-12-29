"""Single source of truth for 7-segment geometry and patterns.

Coordinates are normalised to the upright digit box: u across, v down.
"""
import numpy as np

TU, TV = 0.22, 0.10
SEG_NAMES = "abcdefg"
SEG_BOXES = {  # (u0, u1, v0, v1)
    "a": (0.22, 0.78, 0.00, 0.10), "b": (0.78, 1.00, 0.10, 0.45),
    "c": (0.78, 1.00, 0.55, 0.90), "d": (0.22, 0.78, 0.90, 1.00),
    "e": (0.00, 0.22, 0.55, 0.90), "f": (0.00, 0.22, 0.10, 0.45),
    "g": (0.22, 0.78, 0.45, 0.55)}
PATTERNS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg",
            "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg",
            " ": "", "-": "g", "C": "adef", "E": "adefg"}


def _templates():
    t = np.zeros((11, 7), np.float32)
    for k, ch in enumerate("0123456789 "):
        for s in PATTERNS[ch]:
            t[k, SEG_NAMES.index(s)] = 1.0
    return t


TEMPLATES = _templates()  # rows 0-9 then blank; columns a..g


def derive_slices(crop_w=20, crop_h=32, margin=0.20):
    """Sampling slices per segment, derived from SEG_BOXES.

    The digit body occupies the central 1/(1+2*margin)... of the crop; each
    segment box is mapped to crop pixels, rounded, then inset by 1 px at both
    ends along its long axis.  Returns {seg: (r0, r1, c0, c1)}.
    """
    sx = crop_w / (1 + 2 * margin)
    sy = crop_h / (1 + 2 * margin)
    ox, oy = crop_w * margin / (1 + 2 * margin), crop_h * margin / (1 + 2 * margin)
    out = {}
    for s, (u0, u1, v0, v1) in SEG_BOXES.items():
        c0, c1 = int(round(ox + u0 * sx)), int(round(ox + u1 * sx))
        r0, r1 = int(round(oy + v0 * sy)), int(round(oy + v1 * sy))
        if s in "adg":
            c0, c1 = c0 + 1, c1 - 1
        else:
            r0, r1 = r0 + 1, r1 - 1
        out[s] = (r0, r1, c0, c1)
    return out
