"""Comparing clothing signatures. Each is upper body, then lower body; a half that was not
in view is NaN. See adapters/appearance.py for how they are made."""
from __future__ import annotations

import numpy as np


def _halves(a: np.ndarray) -> np.ndarray:
    """(..., SIZE) signatures -> (..., 2, SIZE / 2): upper and lower body."""
    return a.reshape(*a.shape[:-1], 2, -1)


def blend(old: np.ndarray, new: np.ndarray, keep: float) -> np.ndarray:
    """Each half of the body is updated when it is in view and kept otherwise."""
    a, b = _halves(old), _halves(new)
    mix = keep * a + (1 - keep) * b
    mix /= np.linalg.norm(mix, axis=-1, keepdims=True) * np.sqrt(2)
    mix = np.where(np.isnan(b), a, np.where(np.isnan(a), b, mix))
    return mix.reshape(old.shape)


def look_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """0 same clothes, 1 nothing in common, NaN if no half of the body is known in both."""
    alike = 2 * (_halves(b) * _halves(a)).sum(-1)
    known = ~np.isnan(alike)
    n = known.sum(-1)
    mean = np.where(known, alike, 0).sum(-1) / np.maximum(n, 1)
    return np.where(n > 0, np.sqrt(np.clip(1 - mean, 0, 1)), np.nan)
