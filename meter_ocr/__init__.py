"""Gas meter LCD reading pipeline."""
from .types import Reading, DigitInfo
from .config import Config, load_config


def __getattr__(name):
    if name in ("read_meter", "MeterReader"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)


__all__ = ["read_meter", "MeterReader", "Reading", "Config", "load_config"]
