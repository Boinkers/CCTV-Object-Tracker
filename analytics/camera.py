"""Loads one camera's zones and masks from a JSON file such as cameras/front_road.json.

All points are fractions of the picture, so one file fits every resolution.
A mask works on the bottom-centre of a box, the same point the zones use. A movement
mask only stops the close-up from chasing movement there, such as trees in the wind.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np

from adapters.detections import Detections
from tracker.config import Group
from .zones import Zone

KINDS = {"people": Group.PERSON, "vehicles": Group.VEHICLE}


@dataclass(frozen=True)
class Camera:
    zones: list[Zone]                      # fractions; see zones_for()
    masks: list[tuple[Group, Zone]]
    movement_masks: list[np.ndarray] = field(default_factory=list)   # for CloseUp

    @classmethod
    def load(cls, path: str) -> "Camera":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        zones = [Zone(k, np.array(p, float)) for k, p in d.get("zones", {}).items()]
        masks = [(KINDS[m["for"]], Zone(f"mask {i + 1}", np.array(m["polygon"], float)))
                 for i, m in enumerate(d.get("masks", []))]
        return cls(zones, masks, [np.array(p, float) for p in d.get("movement_masks", [])])

    def zones_for(self, width: int, height: int) -> list[Zone]:
        return [replace(z, polygon=z.polygon * [width, height], frame=(width, height)) for z in self.zones]

    def drop_masked(self, det: Detections) -> Detections:
        w, h = det.frame_size
        keep = [not any(g == m and z.contains((b[0] + b[2]) / 2 / w, b[3] / h)
                        for m, z in self.masks)
                for b, g in zip(det.xyxy, det.groups)]
        return det.take(np.array(keep, dtype=bool))
