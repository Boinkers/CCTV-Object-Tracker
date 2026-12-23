"""Synthetic scenes with ground truth: noisy boxes, misses, weak scores, clutter."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from adapters.detections import PERSON, VEHICLE, Detections
from tracker import SceneState, Tracker

CLASS = {PERSON: 0, VEHICLE: 2}


@dataclass
class Obj:
    path: Callable[[float], tuple]            # t -> (cx, cy, w, h)
    group: int = PERSON
    start: float = 0.0
    end: float = 1e9
    hidden: tuple = ()                        # ((from, to), ...)
    weak: tuple = ()                          # intervals with low scores


def line(x0, y0, vx, vy=0.0, w=40, h=100):
    return lambda t: (x0 + vx * t, y0 + vy * t, w, h)


def _in(t, spans):
    return any(a <= t < b for a, b in spans)


@dataclass
class Result:
    ids: dict = field(default_factory=lambda: defaultdict(list))   # object -> ids in order
    false_ids: set = field(default_factory=set)
    seen: dict = field(default_factory=lambda: defaultdict(int))
    visible: dict = field(default_factory=lambda: defaultdict(int))
    first: dict = field(default_factory=dict)

    @property
    def switches(self) -> int:
        return sum(len(v) - 1 for v in self.ids.values())


def run(objs, seconds=10.0, fps=10.0, seed=0, noise=0.03, miss=0.05, clutter=0.0,
        scene=lambda t: SceneState(), tracker=None, blackout=(), on_frame=None) -> Result:
    rng, trk, res = np.random.default_rng(seed), tracker or Tracker(), Result()
    for f in range(int(seconds * fps)):
        t = f / fps
        rows, truth = [], {}
        for k, o in enumerate(objs):
            if not (o.start <= t < o.end) or _in(t, o.hidden):
                continue
            cx, cy, w, h = o.path(t)
            truth[k] = (cx, cy, h)
            res.visible[k] += 1
            if _in(t, blackout) or rng.random() < miss:
                continue
            e = rng.normal(0, noise * h, 4)
            s = rng.uniform(0.15, 0.35) if _in(t, o.weak) else rng.uniform(0.55, 0.95)
            rows.append((cx - w / 2 + e[0], cy - h / 2 + e[1], cx + w / 2 + e[2],
                         cy + h / 2 + e[3], s, CLASS[o.group], o.group))
        for _ in range(rng.poisson(clutter)):
            x, y = rng.uniform(0, 1920), rng.uniform(0, 1080)
            rows.append((x, y, x + 40, y + 90, rng.uniform(0.1, 0.7), 0, PERSON))
        a = np.array(rows, dtype=float).reshape(-1, 7)
        det = Detections(a[:, :4], a[:, 4], a[:, 5].astype(int), a[:, 6].astype(int))
        out = trk.update(det, 1000 + t, scene(t))
        if on_frame:
            on_frame(t, out)
        for tr in (x for x in out if x.observed):
            cx, cy = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
            near = [(np.hypot(cx - x, cy - y) / h, k) for k, (x, y, h) in truth.items()
                    if objs[k].group == tr.group]
            d, k = min(near, default=(9, -1))
            if d > 0.5:
                res.false_ids.add(tr.id)
                continue
            res.seen[k] += 1
            res.first.setdefault(k, t)
            x, y, h = truth[k]
            if any(j != k and objs[j].group == tr.group and np.hypot(x - u, y - v) < 0.4 * h
                   for j, (u, v, _) in truth.items()):
                continue      # two objects coincide: identity is unknowable right now
            if not res.ids[k] or res.ids[k][-1] != tr.id:
                res.ids[k].append(tr.id)
    return res
