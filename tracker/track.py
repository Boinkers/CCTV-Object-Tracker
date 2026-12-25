from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Group
from .kalman import KalmanState


@dataclass
class Motion:
    """How a vehicle was moving, and enough to restore it as it was then."""
    velocity: np.ndarray             # pixels / s
    time: float
    state: KalmanState
    history: tuple
    votes: dict[int, float]
    score: float


@dataclass
class Track:
    """Bookkeeping for one object. Its Kalman row lives in Tracker.kf."""
    group: Group
    first_seen: float
    id: int = 0                      # 0 until confirmed
    score: float = 0.0               # smoothed detection score
    lost_for: float = 0.0            # 0 when observed in the latest frame
    paused_for: float = 0.0
    parked: bool = False
    travelled: bool = False          # has really moved since it was first seen
    jump: float = 0.0                # its biggest single step, in heights
    exited: bool = False             # drove or walked out of the picture
    hits: deque = field(default_factory=deque)      # times of strong detections
    history: deque = field(default_factory=deque)   # (t, box) observations only
    still_since: tuple[float, np.ndarray] | None = None
    saved: KalmanState | None = None                # filter at last observation
    missed_steps: int = 0
    first_box: np.ndarray | None = None             # where it was first seen
    beside: dict = field(default_factory=dict)      # who stood next to it when it vanished
    run: deque = field(default_factory=lambda: deque(maxlen=60))   # observations since a gap
    slow_since: float | None = None
    motions: deque = field(default_factory=deque)   # recent clear directions of travel
    votes: dict[int, float] = field(default_factory=dict)
    look: np.ndarray | None = None   # clothing colours remembered for this ID
    box: np.ndarray = field(default_factory=lambda: np.zeros(4))  # xyxy, filtered

    @property
    def confirmed(self) -> bool:
        return self.id > 0

    @property
    def observed(self) -> bool:
        return self.lost_for == 0.0

    @property
    def class_id(self) -> int:
        return max(self.votes, key=self.votes.get)

    @property
    def last_obs(self) -> np.ndarray:
        return self.history[-1][1]

    @property
    def last_time(self) -> float:
        return self.history[-1][0]

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre of the box: the point on the ground."""
        return float((self.box[0] + self.box[2]) / 2), float(self.box[3])
