"""Stage 1: load, trim non-camera borders, limit the long side."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Normalised:
    bgr: np.ndarray
    scale: float
    offset_xy: tuple  # (x, y) of the trimmed region in the original image


def _load(image):
    if isinstance(image, (str, Path)):
        data = np.fromfile(str(image), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if isinstance(image, (bytes, bytearray, memoryview)):
        data = np.frombuffer(bytes(image), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            return None
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 1:
            return cv2.cvtColor(image[..., 0], cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 3:
            return np.ascontiguousarray(image)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return None


def _uniform(line):
    return (int(line.max()) - int(line.min()) <= 8
            and (line.mean() >= 240 or line.mean() <= 12))


def _trim(img):
    h, w = img.shape[:2]
    top, bot, left, right = 0, h, 0, w
    lim_v, lim_h = int(0.45 * h), int(0.45 * w)
    while top < lim_v and _uniform(img[top, left:right]):
        top += 1
    while h - bot < lim_v and bot - 1 > top and _uniform(img[bot - 1, left:right]):
        bot -= 1
    while left < lim_h and _uniform(img[top:bot, left]):
        left += 1
    while w - right < lim_h and right - 1 > left and _uniform(img[top:bot, right - 1]):
        right -= 1
    return top, bot, left, right


def normalise(image, max_long_side=960):
    try:
        img = _load(image)
    except Exception:  # noqa: BLE001 - unreadable input is a status, not an exception
        return None
    if img is None or img.size == 0:
        return None
    top, bot, left, right = _trim(img)
    img = img[top:bot, left:right]
    h, w = img.shape[:2]
    if w < 160 or h < 120:
        return None
    scale = 1.0
    long_side = max(h, w)
    if long_side > max_long_side:
        scale = max_long_side / long_side
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return Normalised(np.ascontiguousarray(img), scale, (left, top))
