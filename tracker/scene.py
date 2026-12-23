"""Decides colour / low-light / IR, and flags the seconds around a switch."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SceneMode


@dataclass(frozen=True)
class SceneState:
    mode: SceneMode = SceneMode.COLOUR
    switching: bool = False


@dataclass(frozen=True)
class SceneConfig:
    ir_enter: float = 8.0         # 95th-percentile (max-min) channel spread, 0..255
    ir_exit: float = 14.0
    dark_enter: float = 45.0      # mean brightness, 0..255
    dark_exit: float = 60.0
    hold_s: float = 1.0           # a new mode must persist this long
    jump: float = 25.0            # sudden brightness change (lights on, exposure)
    settle_s: float = 2.0
    max_switching_s: float = 5.0


class SceneMonitor:
    def __init__(self, cfg: SceneConfig = SceneConfig()):
        self.cfg = cfg
        self.mode: SceneMode | None = None
        self._pending: tuple[SceneMode, float] | None = None
        self._luma: float | None = None
        self._switch_start = self._switch_until = -np.inf

    def update(self, frame_bgr: np.ndarray, t: float, ir_active: bool | None = None) -> SceneState:
        """ir_active: the camera's own IR state (ONVIF) if known, otherwise None."""
        c = self.cfg
        step = max(1, min(frame_bgr.shape[:2]) // 120)
        small = frame_bgr[::step, ::step].astype(np.int16)
        spread = float(np.percentile(small.max(-1) - small.min(-1), 95))
        luma = float(small.mean())

        was_ir, was_dark = self.mode == SceneMode.IR, self.mode == SceneMode.LOW_LIGHT
        is_ir = ir_active if ir_active is not None else spread < (c.ir_exit if was_ir else c.ir_enter)
        if is_ir:
            seen = SceneMode.IR
        elif luma < (c.dark_exit if was_dark else c.dark_enter):
            seen = SceneMode.LOW_LIGHT
        else:
            seen = SceneMode.COLOUR

        if self.mode is None:
            self.mode = seen
        elif seen == self.mode:
            self._pending = None
        else:
            if self._pending is None or self._pending[0] != seen:
                self._pending = (seen, t)
                self._trigger(t)
            if t - self._pending[1] >= c.hold_s:
                self.mode, self._pending = seen, None

        if self._luma is not None and abs(luma - self._luma) > c.jump:
            self._trigger(t)
        self._luma = luma
        switching = t < self._switch_until and t - self._switch_start < c.max_switching_s
        return SceneState(self.mode, switching)

    def _trigger(self, t: float) -> None:
        if t >= self._switch_until:
            self._switch_start = t
        self._switch_until = t + self.cfg.settle_s
