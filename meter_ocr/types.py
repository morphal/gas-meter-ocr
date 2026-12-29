"""Public result types."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank", "other"]
STATUSES = ("ok", "low_confidence", "reference_conflict", "not_a_reading",
            "display_not_found", "bad_input")


def _finite(x, default=0.0):
    """JSON has no NaN/inf: a non-finite number is reported as `default` (r5)."""
    return x if x is None or math.isfinite(x) else default


@dataclass
class DigitInfo:
    pos: int
    digit: str
    p: float
    pinned: bool
    glare: bool


@dataclass
class Reading:
    status: str
    value: float | None = None
    value_text: str | None = None
    confidence_pct: float = 0.0
    reference_used: bool = False
    locator: str | None = None
    digits: list = field(default_factory=list)
    unconstrained_value: float | None = None
    artifacts: dict | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "value": _finite(self.value, None),
            "value_text": self.value_text,
            "confidence_pct": _finite(self.confidence_pct),
            "reference_used": self.reference_used,
            "locator": self.locator,
            "digits": [
                {"pos": d.pos, "digit": d.digit, "p": round(_finite(float(d.p)), 4),
                 "pinned": bool(d.pinned), "glare": bool(d.glare)}
                for d in self.digits
            ],
            "unconstrained_value": _finite(self.unconstrained_value, None),
            "artifacts": self.artifacts,
        }

    def to_json(self, indent=None) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)
