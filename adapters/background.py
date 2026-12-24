"""Has this spot looked the same before? Tells a pattern in the background, such as leaves
against a wall, from a person: someone who arrives changes the picture.

It only compares. Whether a person was being tracked there at the time, and what follows
from that, is for the tracker to decide.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .detections import Detections

SHORT_SIDE = 360        # size of the remembered pictures
EVERY_S = 2.0           # one is kept this often...
KEEP_S = 60.0           # ...for this long


class Background:
    def __init__(self):
        self._past: deque[tuple[float, np.ndarray]] = deque()

    def compare(self, frame: np.ndarray, det: Detections, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(K,) times of the remembered pictures and (N, K) likeness of each box to the same
        place then: 1 the same, 0 or less nothing in common. Brightness changes do not matter."""
        h, w = frame.shape[:2]
        scale = min(1.0, SHORT_SIDE / min(h, w))
        now = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2GRAY)
        while self._past and (t - self._past[0][0] > KEEP_S or self._past[0][0] > t
                              or self._past[0][1].shape != now.shape):
            self._past.popleft()
        times = np.array([s for s, _ in self._past])
        alike = np.zeros((len(det), len(times)), np.float32)
        for i, box in enumerate(det.xyxy * scale):
            x1, y1 = np.maximum(np.floor(box[:2]).astype(int), 0)
            x2, y2 = np.ceil(box[2:]).astype(int)
            here = now[y1:y2, x1:x2].astype(np.float32)
            if here.size < 40 or not len(times):
                continue
            here = here - here.mean()
            size = np.sqrt((here * here).sum())
            for k, (_, old) in enumerate(self._past):
                there = old[y1:y2, x1:x2].astype(np.float32)
                there = there - there.mean()
                alike[i, k] = (here * there).sum() / max(size * np.sqrt((there * there).sum()), 1e-6)
        if not self._past or t - self._past[-1][0] >= EVERY_S - 1e-6:
            self._past.append((t, now))
        return times, alike
