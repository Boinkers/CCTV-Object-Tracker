"""Turns any detector's output into one format.

Classes are matched by NAME: rfdetr numbers "person" 1, LibreYOLO numbers it 0.
Run the detector with a confidence of about 0.05-0.10, or the weak boxes the
second matching stage relies on will already be gone.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

PERSON, VEHICLE = 0, 1     # same values as tracker.Group
NAME_TO_GROUP = {"person": PERSON, "bicycle": VEHICLE, "car": VEHICLE, "motorcycle": VEHICLE,
                 "motorbike": VEHICLE, "bus": VEHICLE, "truck": VEHICLE, "van": VEHICLE}


@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) pixels
    scores: np.ndarray      # (N,)
    class_ids: np.ndarray   # (N,) detector's own numbering
    groups: np.ndarray      # (N,) PERSON or VEHICLE
    frame_size: tuple[int, int] | None = None   # (width, height); lets tracks end at the edge
    looks: np.ndarray | None = None             # clothing colours, see adapters/appearance.py
    past: tuple[np.ndarray, np.ndarray] | None = None   # did it look so before? adapters/background.py

    def __len__(self) -> int:
        return len(self.scores)

    def take(self, idx) -> "Detections":
        return Detections(self.xyxy[idx], self.scores[idx], self.class_ids[idx], self.groups[idx],
                          self.frame_size, None if self.looks is None else self.looks[idx],
                          None if self.past is None else (self.past[0], self.past[1][idx]))

    @classmethod
    def empty(cls, frame_size=None) -> "Detections":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.zeros(0, int), frame_size)


def drop_spots(det: Detections, spots) -> Detections:
    """Remove detections that sit exactly on a known false-alarm spot.

    spots: boxes as (x1, y1, x2, y2) fractions of the picture. Only a box of about
    the same size and place is removed, so a person walking past still counts.
    """
    if not len(det) or not len(spots):
        return det
    w, h = det.frame_size
    s = np.asarray(spots, dtype=float).reshape(-1, 4) * [w, h, w, h]
    b = det.xyxy
    wh = np.minimum(b[:, None, 2:], s[None, :, 2:]) - np.maximum(b[:, None, :2], s[None, :, :2])
    inter = np.clip(wh, 0, None).prod(-1)
    area = (b[:, 2:] - b[:, :2]).prod(-1)[:, None] + (s[:, 2:] - s[:, :2]).prod(-1)[None]
    return det.take((inter / (area - inter)).max(1) < 0.4)


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def from_arrays(xyxy, scores, class_ids, names: Mapping[int, str] | Sequence[str],
                dedupe_iou: float = 0.85, frame_size: tuple[int, int] | None = None) -> Detections:
    """Keeps people and vehicles; drops invalid boxes and near-identical duplicates."""
    lookup = dict(names) if isinstance(names, Mapping) else dict(enumerate(names))
    xyxy = _np(xyxy).astype(float).reshape(-1, 4)
    scores = _np(scores).astype(float).reshape(-1)
    class_ids = _np(class_ids).astype(int).reshape(-1)
    groups = np.array([NAME_TO_GROUP.get(str(lookup.get(int(c), "")).lower(), -1)
                       for c in class_ids], dtype=int)
    ok = ((groups >= 0) & np.isfinite(xyxy).all(1) & np.isfinite(scores)
          & (xyxy[:, 2] - xyxy[:, 0] > 1) & (xyxy[:, 3] - xyxy[:, 1] > 1))
    det = Detections(xyxy, scores, class_ids, groups, frame_size).take(ok)
    return det.take(_dedupe(det, dedupe_iou))


def _dedupe(det: Detections, limit: float) -> np.ndarray:
    """RF-DETR has no NMS, and YOLO can report one vehicle as both car and truck."""
    order = np.argsort(-det.scores, kind="stable")
    if len(order) < 2:
        return order
    b = det.xyxy[order]
    lt = np.maximum(b[:, None, :2], b[None, :, :2])
    rb = np.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = (b[:, 2:] - b[:, :2]).prod(-1)
    over = inter / (area[:, None] + area[None] - inter)
    over[det.groups[order][:, None] != det.groups[order][None]] = 0
    keep: list[int] = []
    for i in range(len(order)):
        if not keep or over[i, keep].max() < limit:
            keep.append(i)
    return order[keep]


def from_libreyolo(result, names=None) -> Detections:
    """One LibreYOLO Results object."""
    b = result.boxes
    height, width = result.orig_shape[:2]
    if b is None or len(b) == 0:
        return Detections.empty((width, height))
    return from_arrays(b.xyxy, b.conf, b.cls, names if names is not None else result.names,
                       frame_size=(width, height))


def from_rfdetr(result, names, frame_size: tuple[int, int]) -> Detections:
    """One supervision.Detections from the rfdetr package. frame_size: (width, height).
    names: rfdetr.assets.coco_classes.COCO_CLASSES, or your own mapping."""
    if len(result.xyxy) == 0:
        return Detections.empty(frame_size)
    return from_arrays(result.xyxy, result.confidence, result.class_id, names,
                       frame_size=frame_size)
