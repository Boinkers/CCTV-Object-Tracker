"""Scores identities, not alerts: does every person and vehicle keep one ID?

    python -m bench.ids --recordings DIR

Replays detections saved with `show_clip.py --record DIR/<name>.pkl` through the tracker
and compares the tracks with bench/labels/<name>.json, so a tracker change is measured in
seconds. After changing anything that finds objects (adapters/), record again first.
Compare settings with --shake 24: a single replay is partly luck.

A label file lists moments ("times", seconds) and, for each object, its box at those
moments as fractions of the picture: [x1, y1, x2, y2, visible]. At a listed moment EVERY
person and vehicle in view has a box. visible 0: mostly hidden, so not finding it is
no mistake.

"unnamed" lists, per moment, the boxes of real people too small to tell who is who. A track
there is no mistake, and neither is missing them.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker import Tracker

LABELS = Path(__file__).resolve().parent / "labels"
MIN_IOU = 0.4
COINCIDE = 0.6          # two objects overlapping this much: nobody can say who is who


@dataclass
class Score:
    people: int = 0                  # labelled objects, vehicles included
    boxes: int = 0                   # clearly visible labelled boxes
    missed: int = 0                  # of those, how many no track covered
    never: int = 0                   # objects no track ever covered
    switches: int = 0                # an object's ID differs from the one it had before
    extra_ids: int = 0               # IDs per object beyond the first
    shared: int = 0                  # IDs that were on more than one object
    false_ids: int = 0               # IDs that were never on any object
    idtp: int = 0
    track_boxes: int = 0
    history: dict = field(default_factory=dict)
    events: list = field(default_factory=list)     # (seconds, kind, object, ID, ID before)

    @property
    def idf1(self) -> float:
        """Share of boxes with the right identity over the whole clip (1 = perfect)."""
        return 2 * self.idtp / max(1, self.boxes + self.track_boxes)

    def __add__(self, o: "Score") -> "Score":
        names = [n for n in self.__dataclass_fields__ if n not in ("history", "events")]
        return Score(**{n: getattr(self, n) + getattr(o, n) for n in names})


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    wh = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = np.clip(wh, 0, None).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-12)


def score(label: dict, tracks_at) -> Score:
    """tracks_at(t) -> [(id, group name, box as fractions)] shown at that moment."""
    out, seen = Score(people=len(label["objects"])), defaultdict(list)
    on, pairs, everyone, started, unnamed = defaultdict(set), Counter(), set(), {}, set()
    for t in label["times"]:
        truth = [(name, o["group"], o["boxes"][str(t)])
                 for name, o in label["objects"].items() if str(t) in o["boxes"]]
        shown = tracks_at(t)
        for i in sorted({i for i, _, _ in shown} - everyone):
            started[i] = t
        everyone |= {i for i, _, _ in shown}
        out.boxes += sum(bool(b[4]) for _, _, b in truth)
        hit = {}
        if truth and shown:
            g = np.array([b[:4] for _, _, b in truth], float)
            m = overlap(g, np.array([b for _, _, b in shown], float))
            m[[[a[1] != s[1] for s in shown] for a in truth]] = 0
            rows, cols = linear_sum_assignment(-np.where(m >= MIN_IOU, m, 0))
            hit = {r: c for r, c in zip(rows, cols) if m[r, c] >= MIN_IOU}
            crowd = overlap(g, g) - np.eye(len(g))
        ignored = {c for r, c in hit.items() if not truth[r][2][4]}
        if shown and (far := label.get("unnamed", {}).get(str(t))):
            m = overlap(np.array([b for _, _, b in shown], float), np.array(far, float))
            there = {c for c in np.flatnonzero(m.max(1) >= MIN_IOU)
                     if c not in hit.values() and shown[c][1] == "person"}
            ignored |= there
            unnamed |= {shown[c][0] for c in there}
        out.track_boxes += len(shown) - len(ignored)
        for r, (name, _, box) in enumerate(truth):
            if r not in hit:
                out.missed += bool(box[4])
                if box[4]:
                    out.events.append((t, "missed", name, None, None))
                continue
            i = shown[hit[r]][0]
            on[i].add(name)
            if box[4]:
                pairs[name, i] += 1
            if crowd[r].max() < COINCIDE and (not seen[name] or seen[name][-1][1] != i):
                if seen[name]:
                    out.events.append((t, "switch", name, i, seen[name][-1][1]))
                seen[name].append((t, i))
    names, ids = list(label["objects"]), sorted(everyone)
    if names and ids:
        m = np.array([[pairs[n, i] for i in ids] for n in names])
        rows, cols = linear_sum_assignment(-m)
        out.idtp = int(m[rows, cols].sum())
    out.never = sum(not seen[n] for n in names)
    out.switches = sum(max(0, len(v) - 1) for v in seen.values())
    out.extra_ids = sum(max(0, len({i for _, i in v}) - 1) for v in seen.values())
    # an ID counts as shared only through moments when the objects were clearly apart
    owners = defaultdict(set)
    for n, v in seen.items():
        for _, i in v:
            owners[i].add(n)
    out.shared = sum(len(v) > 1 for v in owners.values())
    out.false_ids = len(everyone - set(on) - unnamed)
    out.events += [(started[i], "false", None, i, None) for i in sorted(everyone - set(on) - unnamed)]
    out.events.sort(key=lambda e: e[0])
    out.history = dict(seen)
    return out


def replay(recording: dict, tracker=None):
    """Runs the tracker over a recording. Returns the function score() needs."""
    trk, size, shown = tracker or Tracker(), np.array([*recording["size"]] * 2, float), {}
    for _, t, det, scene in recording["frames"]:
        shown[t] = [(k.id, k.group.name.lower(), k.box / size)
                    for k in trk.update(det, t, scene) if k.observed]
    times = np.array(sorted(shown))
    return lambda t: shown[times[np.abs(times - t).argmin()]]


def shaken(recording: dict, seed: int) -> dict:
    """The same clip as if filmed again: boxes move by about 1 % of their height, scores
    shift a little and 3 % of the detections are gone. A setting that only wins on the
    untouched recording was luck."""
    rng, frames = np.random.default_rng(seed), []
    for n, t, det, scene in recording["frames"]:
        d = det.take(np.flatnonzero(rng.random(len(det)) >= 0.03))
        tall = d.xyxy[:, 3:4] - d.xyxy[:, 1:2]
        d.xyxy = d.xyxy + rng.normal(0, 0.01, d.xyxy.shape) * tall
        d.scores = np.clip(d.scores + rng.normal(0, 0.03, len(d)), 0.01, 0.99)
        frames.append((n, t, d, scene))
    return {**recording, "frames": frames}


def _shaken_score(job) -> Score:
    label, recording, seed = job
    return score(json.loads(label.read_text()), replay(shaken(pickle.loads(recording.read_bytes()), seed)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--recordings", required=True, type=Path)
    p.add_argument("--only", default="", help="clips whose name contains this")
    p.add_argument("-v", action="store_true", help="show which IDs each object had, and when")
    p.add_argument("--shake", type=int, default=0, metavar="N",
                   help="average over N slightly changed copies of every clip; use to compare settings")
    a = p.parse_args()
    if a.shake:
        jobs = [(f, a.recordings / f"{f.stem}.pkl", k) for f in sorted(LABELS.glob("*.json"))
                if a.only in f.stem and (a.recordings / f"{f.stem}.pkl").exists() for k in range(a.shake)]
        with ProcessPoolExecutor() as pool:
            results = list(pool.map(_shaken_score, jobs, chunksize=4))
        for name in [*dict.fromkeys(f.stem for f, _, _ in jobs), "ALL"]:
            s = sum((r for r, j in zip(results, jobs) if name in ("ALL", j[0].stem)), Score())
            print(f"{name:>16}  switches {s.switches / a.shake:5.1f}   extra IDs {s.extra_ids / a.shake:5.1f}   "
                  f"shared IDs {s.shared / a.shake:4.1f}   missed {s.missed / a.shake:5.1f}   "
                  f"false IDs {s.false_ids / a.shake:4.1f}   IDF1 {s.idf1:.3f}")
        return 0
    total = Score()
    head = ("objects", "never seen", "missed", "switches", "extra IDs", "shared IDs", "false IDs", "IDF1")
    print(f"{'clip':>16}" + "".join(f"{h:>12}" for h in head))

    def show(name, s):
        cells = (s.people, s.never, f"{s.missed}/{s.boxes}", s.switches, s.extra_ids, s.shared,
                 s.false_ids, f"{s.idf1:.3f}" if s.boxes + s.track_boxes else "-")
        print(f"{name:>16}" + "".join(f"{c:>12}" for c in cells))

    for f in sorted(LABELS.glob("*.json")):
        rec = a.recordings / f"{f.stem}.pkl"
        if a.only not in f.stem:
            continue
        if not rec.exists():
            print(f"{f.stem:>16}  no recording")
            continue
        s = score(json.loads(f.read_text()), replay(pickle.loads(rec.read_bytes())))
        show(f.stem, s)
        if a.v:
            for name, v in s.history.items():
                print(f"{'':>20}{name}: " + ", ".join(f"ID {i} from {t:g}s" for t, i in v))
        total += s
    show("ALL", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
