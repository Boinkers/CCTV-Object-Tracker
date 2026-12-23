"""Clothing-colour signature for each person, used to keep IDs apart in groups.

Upper and lower body are described separately by colour histograms. It needs a
colour picture: on infra-red frames the tracker ignores it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .detections import PERSON, Detections

HUES, GREYS = 12, 6
SIZE = 2 * (2 * HUES + GREYS)


GROUND = 110.0         # brightness the ground is scaled towards
MIN_VISIBLE = 0.3      # of the upper and of the lower body


def _histogram(hsv: np.ndarray) -> np.ndarray:
    """hsv: (K, 3) pixels."""
    h, s, v = hsv.astype(np.float32).T
    colourful = np.clip((s - 30) / 50, 0, 1) * np.clip((v - 25) / 40, 0, 1)
    # soft bins: a shade on the border between two bins counts for both
    n, pos = 2 * HUES + GREYS, h / 180 * HUES
    lo, frac = np.floor(pos).astype(int), pos - np.floor(pos)
    shade = (v > 110).astype(int) * HUES
    out = np.bincount(lo % HUES + shade, colourful * (1 - frac), n)
    out += np.bincount((lo + 1) % HUES + shade, colourful * frac, n)
    pos = np.clip(v / 256 * GREYS - 0.5, 0, GREYS - 1.001)
    lo, frac = pos.astype(int), pos - pos.astype(int)
    out += np.bincount(2 * HUES + lo, (1 - colourful) * (1 - frac), n)
    out += np.bincount(2 * HUES + lo + 1, (1 - colourful) * frac, n)
    return out / max(out.sum(), 1e-6)


def _light_gain(frame: np.ndarray, det: Detections, i: int) -> float:
    """Evens out street-light differences using the ground beside the feet."""
    x1, y1, x2, y2 = det.xyxy[i]
    w, h = x2 - x1, y2 - y1
    strip = frame[max(0, int(y2 - 0.12 * h)):int(y2 + 0.04 * h),
                  max(0, int(x1 - 0.8 * w)):int(x2 + 0.8 * w)]
    if strip.size == 0:
        return 1.0
    ground = float(np.median(strip.max(-1)))
    return float(np.clip((GROUND / max(ground, 1.0)) ** 0.6, 0.6, 1.6))


def describe(frame: np.ndarray, det: Detections) -> np.ndarray:
    """(N, SIZE) signatures, NaN for vehicles, tiny boxes and people mostly hidden.

    Only the part of a person not covered by a nearer box is used, so somebody
    half behind a friend is described by their own clothes, not the friend's.
    """
    out = np.full((len(det), SIZE), np.nan, dtype=np.float32)
    height, width = frame.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(det.xyxy):
        w, h = x2 - x1, y2 - y1
        if det.groups[i] != PERSON or h < 24 or w < 8:
            continue
        nearer = [b for j, b in enumerate(det.xyxy)
                  if j != i and b[3] > y2 and b[0] < x2 and b[2] > x1 and b[1] < y2
                  and det.scores[j] > 0.25]
        # sample a fixed grid, so large and small people cost the same
        gx = np.linspace(x1 + 0.12 * w, x2 - 0.12 * w, 20)
        gain = _light_gain(frame, det, i)
        parts = []
        for top, bottom in ((0.15, 0.48), (0.52, 0.88)):
            gy = np.linspace(y1 + top * h, y1 + bottom * h, 24)
            px, py = np.meshgrid(gx, gy)
            px, py = px.ravel(), py.ravel()
            free = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            for b in nearer:
                free &= ~((px >= b[0]) & (px <= b[2]) & (py >= b[1]) & (py <= b[3]))
            if free.mean() < MIN_VISIBLE:
                break
            pixels = frame[py[free].astype(int), px[free].astype(int)]
            pixels = np.clip(pixels * gain, 0, 255).astype(np.uint8)
            parts.append(_histogram(cv2.cvtColor(pixels[None], cv2.COLOR_BGR2HSV)[0]))
        if len(parts) == 2:
            out[i] = np.sqrt(np.concatenate(parts) / 2)     # unit length
    return out


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, M) Hellinger distance: 0 same colours, 1 nothing in common."""
    return np.sqrt(np.clip(1 - a @ b.T, 0, 1))
