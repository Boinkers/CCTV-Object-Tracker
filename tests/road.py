"""Road scenes with what a real camera adds: boxes cut off at the frame edge,
and a far vehicle hidden (fully or partly) by a nearer one."""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from adapters.detections import Detections
from tracker import Tracker

W, H = 1920, 1080


def car(t0, direction, speed, y, w=320, h=150, group=1):
    """Enters at time t0 from the left (+1) or right (-1); larger y is nearer."""
    x0 = -w / 2 if direction > 0 else W + w / 2
    return dict(t0=t0, x=lambda t: x0 + direction * speed * (t - t0), y=y, w=w, h=h, group=group)


def frame_boxes(objs, t):
    rows = []
    for k, o in enumerate(objs):
        if t < o["t0"]:
            continue
        x = o["x"](t)
        box = [max(0, x - o["w"] / 2), max(0, o["y"] - o["h"] / 2),
               min(W, x + o["w"] / 2), min(H, o["y"] + o["h"] / 2)]
        if box[2] - box[0] > 0.15 * o["w"]:
            rows.append((k, box, o))
    rows.sort(key=lambda r: -r[1][3])              # nearest first
    out = []
    for i, (k, b, o) in enumerate(rows):
        b = list(b)
        cover = 0.0
        for _, n, _ in rows[:i]:
            iw = min(b[2], n[2]) - max(b[0], n[0])
            ih = min(b[3], n[3]) - max(b[1], n[1])
            if iw > 0 and ih > 0:
                cover = max(cover, iw * ih / ((b[2] - b[0]) * (b[3] - b[1])))
                if 0.25 < iw / (b[2] - b[0]) < 0.95:    # detector boxes the visible part
                    if n[0] <= b[0]:
                        b[0] = 0.5 * b[0] + 0.5 * n[2]
                    else:
                        b[2] = 0.5 * b[2] + 0.5 * n[0]
        out.append((k, b, cover, o["group"]))
    return out


def play(objs, seconds, fps=5, seed=0, miss=0.05, noise=0.02, tracker=None, trace=False):
    """Returns object -> ids in order, and id -> objects in order."""
    rng, trk = np.random.default_rng(seed), tracker or Tracker()
    ids, owners = defaultdict(list), defaultdict(list)
    for f in range(int(seconds * fps)):
        t = f / fps
        rows, src = [], []
        for k, b, cover, g in frame_boxes(objs, t):
            if rng.random() < miss or cover > 0.7:
                continue
            e = rng.normal(0, noise * objs[k]["h"], 4)
            s = rng.uniform(.55, .95) * (1 - 0.7 * cover)
            rows.append([*(np.array(b) + e), s, 2 if g else 0, g]); src.append((k, cover))
        a = np.array(rows, float).reshape(-1, 7)
        a[:, [0, 2]] = a[:, [0, 2]].clip(0, W); a[:, [1, 3]] = a[:, [1, 3]].clip(0, H)
        out = trk.update(Detections(a[:, :4], a[:, 4], a[:, 5].astype(int), a[:, 6].astype(int),
                                    (W, H)), t)
        if trace:
            print(f"{t:.1f}", [(o.id, *o.box.round().astype(int)[[0, 2]].tolist(), o.missed_steps) for o in out],
                  "| det", [(k, int(r[0]), int(r[2]), round(r[4], 2)) for (k, _), r in zip(src, rows)])
        for o in (o for o in out if o.observed):
            # whose detection was this? judged by the raw box, not position guesses
            d = [np.abs(np.array(r[:4]) - np.r_[np.array(o.last_obs[:2]) - np.array(o.last_obs[2:]) / 2,
                 np.array(o.last_obs[:2]) + np.array(o.last_obs[2:]) / 2]).sum() for r in rows]
            j = int(np.argmin(d))
            k = src[j][0]
            for m, a_, b_ in ((ids, k, o.id), (owners, o.id, k)):
                if not m[a_] or m[a_][-1] != b_:
                    m[a_].append(b_)
    return ids, owners


def scenes(rng):
    """Your sequence and its variations, with random speeds, gaps and lanes."""
    v = lambda: rng.uniform(350, 1100)
    near, far = rng.uniform(640, 700), rng.uniform(560, 610)
    gap = rng.uniform(0.2, 2.8)
    va = v(); gone = (W + 320) / va
    vb, vc = v(), v()
    tb = gone + gap
    meet = rng.uniform(0.3, 0.7) * W / vb
    tc = max(0.0, tb + meet - (W - vb * meet) / vc)
    return {
        "out left, new one in left": ([car(0, -1, va, far), car(tb, 1, vb, near)], tb + W / vb),
        "out left, new one in right": ([car(0, -1, va, far), car(tb, -1, vb, far)], tb + W / vb),
        "opposite lanes, far one blocked": ([car(0, 1, vb, near), car(max(0, tc - tb), -1, vc, far)], 1 + W / min(vb, vc)),
        "opposite lanes, near one new": ([car(0, 1, vb, far), car(max(0, tc - tb), -1, vc, near)], 1 + W / min(vb, vc)),
        "same way, overtaking": ([car(0, 1, 400, far), car(1.2, 1, 800, near)], 5.5),
        "your full sequence": ([car(0, -1, va, far), car(tb, 1, vb, near), car(tc, -1, vc, far)], tb + W / min(vb, vc) + 1),
    }


def score(n=200, fps=5, make=Tracker, base=0):
    res = {}
    for s in range(n):
        for name, (objs, secs) in scenes(np.random.default_rng(base + s)).items():
            ids, owners = play(objs, secs, fps=fps, seed=s, tracker=make())
            r = res.setdefault(name, [0, 0, 0])
            r[0] += any(len(set(o)) > 1 for o in owners.values())     # one ID on two vehicles
            r[1] += any(len(set(i)) > 1 for i in ids.values())        # one vehicle, two IDs
            r[2] += len(ids) < len(objs)
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for fps in (5, 10):
        print(f"\n{fps} FPS, {n} runs each {'ID reused':>18}{'ID changed':>12}{'missed':>8}")
        for k, r in score(n, fps, base=9000).items():
            print(f"{k:34}{r[0]:8}{r[1]:12}{r[2]:8}")
