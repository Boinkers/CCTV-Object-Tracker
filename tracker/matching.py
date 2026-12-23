"""Box geometry and gated linear assignment. Boxes here are [cx, cy, w, h]."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

BLOCKED = 1e6


def xyxy_to_cxcywh(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                            b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])


def cxcywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    half = b[..., 2:] / 2
    return np.concatenate([b[..., :2] - half, b[..., :2] + half], axis=-1)


def iou(a: np.ndarray, b: np.ndarray, expand: np.ndarray | float = 0.0) -> np.ndarray:
    """(N,M) IoU. `expand` grows both boxes per side by that share of their size,
    so boxes that no longer touch at low FPS still get a useful overlap."""
    grow = 1 + 2 * np.broadcast_to(np.asarray(expand, dtype=float), (len(a),))[:, None]
    aw, ah = a[:, None, 2] * grow, a[:, None, 3] * grow
    bw, bh = b[None, :, 2] * grow, b[None, :, 3] * grow
    dx = np.abs(a[:, None, 0] - b[None, :, 0])
    dy = np.abs(a[:, None, 1] - b[None, :, 1])
    iw = np.clip(np.minimum(np.minimum(aw, bw), (aw + bw) / 2 - dx), 0, None)
    ih = np.clip(np.minimum(np.minimum(ah, bh), (ah + bh) / 2 - dy), 0, None)
    inter = iw * ih
    return inter / np.maximum(aw * ah + bw * bh - inter, 1e-9)


def assign(cost: np.ndarray, max_cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Optimal assignment; pairs above max_cost are never returned.

    max_cost is also the price of leaving a track free. With a huge price instead,
    the solver would swap good matches around just to give every track something.
    """
    if cost.size == 0:
        e = np.zeros(0, dtype=int)
        return e, e
    c = np.minimum(cost, max_cost)
    rows, cols = linear_sum_assignment(c)
    ok = c[rows, cols] < max_cost
    return rows[ok], cols[ok]
