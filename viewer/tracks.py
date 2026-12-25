"""Runs the current tracker over one recording and prints everything the site draws, as JSON.

The site starts this as a new process each time a clip is opened, so it always shows what
the code does now.    python -m viewer.tracks NAME [MODEL]
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from adapters.onnx_yolo import squares
from analytics.camera import Camera
from bench.ids import LABELS, score
from tracker import Tracker

from .prepare import DATA, DEFAULT, ROOT, recording


def build(name: str, model: str = DEFAULT) -> dict:
    about = json.loads((DATA / f"{name}.json").read_text())
    about.pop("source", None)
    rec = pickle.loads(recording(name, model).read_bytes())
    size = np.array([*rec["size"]] * 2, float)
    trk, frames, shown = Tracker(), [], {}
    box = lambda b: [round(float(v), 4) for v in b / size]
    closeups = rec.get("closeups")         # recordings from before v14.4 lack them
    for i, (n, t, det, scene) in enumerate(rec["frames"]):
        tracks = trk.update(det, t, scene)
        shown[t] = [(k.id, k.group.name.lower(), k.box / size) for k in tracks if k.observed]
        frames.append({
            "n": n, "t": round(t, 2), "mode": scene.mode.name.lower().replace("_", " "),
            "tracks": [[k.id, int(k.group), *box(k.box), int(k.observed), round(float(k.score), 2)]
                       for k in tracks],
            "dets": [[int(g), *box(b), round(float(s), 2)]
                     for b, s, g in zip(det.xyxy, det.scores, det.groups)]})
        if closeups and closeups[i]:
            x, y, side = closeups[i]
            frames[-1]["closeup"] = box(np.array([x, y, x + side, y + side]))
    out = {**about, "model": model, "run": rec.get("run"), "closeups": closeups is not None,
           "squares": [box(np.array(s)) for s in squares(*rec["size"])],
           "seen": frames, "labels": None, "score": None, "events": [], "zones": {}}
    if about["camera"]:
        out["zones"] = {z.name: z.polygon.tolist() for z in Camera.load(str(ROOT / about["camera"])).zones}
    if (f := LABELS / f"{name}.json").exists():
        label, times = json.loads(f.read_text()), np.array(sorted(shown))
        s = score(label, lambda t: shown[times[np.abs(times - t).argmin()]])
        out["labels"] = [{"t": t, "boxes": {n: o["boxes"][str(t)] for n, o in label["objects"].items()
                                            if str(t) in o["boxes"]}} for t in label["times"]]
        out["score"] = {k: getattr(s, k) for k in ("people", "boxes", "missed", "switches",
                                                   "extra_ids", "false_ids")} | {
            "idf1": round(s.idf1, 3) if s.boxes + s.track_boxes else None}
        out["events"] = s.events
    return out


if __name__ == "__main__":
    json.dump(build(*sys.argv[1:3]), sys.stdout, separators=(",", ":"))
