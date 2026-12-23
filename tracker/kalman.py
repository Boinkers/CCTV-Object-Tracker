"""Constant-velocity Kalman filter on [cx, cy, w, h] with velocities per second.

F, Q and R never couple the four axes, so the usual 8x8 filter splits exactly
into four independent 2-state filters. Every step is then plain array
arithmetic over all tracks, with no matrix inversion.

    pos, vel : (N, 4)
    cov      : (N, 4, 3)   entries P_pp, P_pv, P_vv
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SIZE = 2.0


@dataclass
class KalmanState:
    pos: np.ndarray
    vel: np.ndarray
    cov: np.ndarray

    @classmethod
    def empty(cls) -> "KalmanState":
        return cls(np.zeros((0, 4)), np.zeros((0, 4)), np.zeros((0, 4, 3)))

    def __len__(self) -> int:
        return len(self.pos)

    def take(self, idx) -> "KalmanState":
        """Copy of the selected rows."""
        return KalmanState(self.pos[idx].copy(), self.vel[idx].copy(), self.cov[idx].copy())

    def put(self, idx, other: "KalmanState") -> None:
        self.pos[idx], self.vel[idx], self.cov[idx] = other.pos, other.vel, other.cov

    def append(self, other: "KalmanState") -> "KalmanState":
        return KalmanState(np.concatenate([self.pos, other.pos]),
                           np.concatenate([self.vel, other.vel]),
                           np.concatenate([self.cov, other.cov]))


def initiate(z: np.ndarray, r: np.ndarray, v0_std: np.ndarray, size_v0_ratio: float) -> KalmanState:
    """z: (N,4) boxes, r: (N,4) variances, v0_std: (N,) heights/s."""
    h = z[:, 3:4]
    v = np.repeat((v0_std[:, None] * h) ** 2, 4, axis=1)
    v[:, 2:] *= size_v0_ratio ** 2
    return KalmanState(z.astype(float).copy(), np.zeros_like(z, dtype=float),
                       np.stack([r, np.zeros_like(r), v], axis=-1))


def predict(s: KalmanState, dt: float, psd: np.ndarray, size_psd_ratio: float) -> None:
    """In place. psd: (N,) acceleration noise in heights^2/s^3 (0 freezes growth)."""
    q = np.repeat((psd * s.pos[:, 3] ** 2)[:, None], 4, axis=1)
    q[:, 2:] *= size_psd_ratio
    pp, pv, vv = s.cov[..., 0], s.cov[..., 1], s.cov[..., 2]
    s.cov = np.stack([pp + 2 * dt * pv + dt * dt * vv + q * dt ** 3 / 3,
                      pv + dt * vv + q * dt * dt / 2,
                      vv + q * dt], axis=-1)
    s.pos = s.pos + s.vel * dt
    s.pos[:, 2:] = np.maximum(s.pos[:, 2:], MIN_SIZE)


def update(s: KalmanState, z: np.ndarray, r: np.ndarray) -> None:
    """In place. z, r: (N,4)."""
    pp, pv, vv = s.cov[..., 0], s.cov[..., 1], s.cov[..., 2]
    inv = 1.0 / (pp + r)
    kp, kv = pp * inv, pv * inv
    y = z - s.pos
    s.pos = s.pos + kp * y
    s.vel = s.vel + kv * y
    s.cov = np.stack([(1 - kp) * pp, (1 - kp) * pv, vv - kv * pv], axis=-1)
    s.pos[:, 2:] = np.maximum(s.pos[:, 2:], MIN_SIZE)
