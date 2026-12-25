"""Chooses one small area per frame to look at again in full detail.

The same rule runs on every camera: nothing here knows where the camera points.
It looks where something small is moving, and prefers what has not been identified
yet and what has not been looked at for a while. Sizes are shares of the picture's
short side, so they hold for any resolution.
"""
from __future__ import annotations

import cv2
import numpy as np

from .detections import Detections

SIDE = 0.5              # close-up size
SMALL = 0.20            # things taller than this need no close-up
ANALYSIS = 360          # short side of the picture used to look for movement
MIN_DETAIL = 1.3        # pixels per model pixel needed for a close-up to add anything


class CloseUp:
    def __init__(self, model_size: int, ignore: list[np.ndarray] | None = None):
        """ignore: areas (fractions of the picture) where movement means nothing, such
        as trees. Only the close-up skips them; people there are still detected."""
        self.model_size = model_size
        self.ignore = ignore or []
        self._background: np.ndarray | None = None
        self._time = 0.0
        self._looks: list[tuple[float, float, float]] = []      # (time, x, y)

    def choose(self, frame: np.ndarray, last: Detections | None, tracks, t: float):
        """(x0, y0, side) in pixels, or None. `last`: previous frame's detections,
        weak ones included. `tracks`: every track, unconfirmed ones included."""
        h, w = frame.shape[:2]
        short = min(h, w)
        side = int(SIDE * short)
        moving = self._movement(frame, t)
        if side < MIN_DETAIL * self.model_size or moving is None:
            return None
        spots = []                                   # (x, y, weight)
        scale = moving.shape[0] / h

        def moves(x1, y1, x2, y2) -> bool:
            a, b = int(max(0, x1) * scale), int(max(0, y1) * scale)
            part = moving[b:int(y2 * scale) + 1, a:int(x2 * scale) + 1]
            return part.size > 0 and part.mean() > 0.05

        for trk in tracks:
            x1, y1, x2, y2 = trk.box
            if y2 - y1 < SMALL * short and (trk.missed_steps > 0 or moves(*trk.box)):
                spots.append(((x1 + x2) / 2, (y1 + y2) / 2, 1.0 if trk.confirmed else 3.0))
        if last is not None:
            for (x1, y1, x2, y2), s in zip(last.xyxy, last.scores):
                if y2 - y1 < SMALL * short and s < 0.5 and moves(x1, y1, x2, y2):
                    spots.append(((x1 + x2) / 2, (y1 + y2) / 2, 2.0))
        known = len(spots)
        n, _, stats, centres = cv2.connectedComponentsWithStats(
            cv2.dilate(moving, np.ones((5, 5), np.uint8)))
        blobs = [(stats[i, cv2.CC_STAT_AREA], centres[i]) for i in range(1, n)
                 if stats[i, cv2.CC_STAT_HEIGHT] < SMALL * ANALYSIS]
        for _, (x, y) in sorted(blobs, key=lambda b: -b[0])[:20]:
            spots.append((x / scale, y / scale, 0.5))
        if not spots:
            return None

        p = np.array(spots)
        self._looks = [q for q in self._looks if t - q[0] <= 1.0]
        wait = np.ones(len(p))
        for when, x, y in self._looks:
            seen = (np.abs(p[:, 0] - x) < 0.4 * side) & (np.abs(p[:, 1] - y) < 0.4 * side)
            wait[seen] = np.minimum(wait[seen], t - when)
        near = ((np.abs(p[:, None, 0] - p[None, :, 0]) < 0.35 * side)
                & (np.abs(p[:, None, 1] - p[None, :, 1]) < 0.35 * side))
        value = near * (p[:, 2] * (0.3 + wait))[None]
        # Plain movement counts once however many bits it comes in: ten moving leaves
        # must not outweigh one person.
        value = value[:, :known].sum(1) + value[:, known:].max(1, initial=0)
        best = near[int(np.argmax(value))]
        x, y = np.average(p[best, :2], axis=0, weights=p[best, 2])
        self._looks.append((t, x, y))
        return (int(np.clip(x - side / 2, 0, w - side)), int(np.clip(y - side / 2, 0, h - side)), side)

    def _movement(self, frame: np.ndarray, t: float) -> np.ndarray | None:
        """1 where the picture differs from its recent average."""
        step = max(1, min(frame.shape[:2]) // ANALYSIS)
        grey = cv2.GaussianBlur(cv2.cvtColor(frame[::step, ::step], cv2.COLOR_BGR2GRAY),
                                (3, 3), 0).astype(np.float32)
        dt, self._time = min(1.0, max(0.0, t - self._time)), t
        if self._background is None or self._background.shape != grey.shape:
            self._background = grey
            return None
        diff = np.abs(grey - self._background)
        cv2.accumulateWeighted(grey, self._background, 1 - np.exp(-dt / 3.0))
        out = (diff > max(10.0, 5 * float(np.median(diff)))).astype(np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if out.mean() > 0.2:                         # lights on or off, IR switch
            self._background = grey
            return None
        for area in self.ignore:
            cv2.fillPoly(out, [np.round(area * out.shape[::-1]).astype(np.int32)], 0)
        return out
