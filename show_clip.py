"""Draw tracks on a clip, list each one, and time each step.

    PYTHONPATH=. python show_clip.py clip.mp4 --model model.onnx --camera cameras/front_road.json
    PYTHONPATH=. python show_clip.py clip.mp4 --model LibreYOLO9s.pt --size 640
"""
import argparse
import pickle
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from adapters.appearance import describe
from adapters.closeup import CloseUp
from adapters.detections import drop_spots
from analytics.camera import Camera
from analytics.zones import ZoneMonitor
from tracker import SceneMonitor, Tracker

COLOURS = {"PERSON": (60, 200, 60), "VEHICLE": (255, 160, 40)}


MAX_WIDTH = 1280        # of the video that is written


def load_detector(model: str, size: int):
    """Returns (function: BGR frame, close-up -> Detections, names, description, input size)."""
    if model.endswith(".onnx"):
        from adapters.onnx_yolo import OnnxYolo
        d = OnnxYolo(model)
        return d, d.names, f"{Path(model).name}, {d.provider}", min(d.size)
    from libreyolo import LibreYOLO
    from adapters.detections import from_libreyolo
    m = LibreYOLO(model)

    def detect(frame, closeup=None):
        r = m(frame, conf=0.08, color_format="bgr", imgsz=size)
        return from_libreyolo(r[0] if isinstance(r, list) else r)
    return detect, m.names, f"{Path(model).name} at {size}, no squares or close-up", None


class Clock:
    """Seconds since the start, from the recording's own timestamps. Many cameras
    drop frames at night, so counting frames would run fast or slow."""

    def __init__(self, clip, fps: float):
        self.clip, self.fps, self.count, self.first, self.last = clip, fps, 0, None, 0.0

    def now(self) -> float:
        stamp = self.clip.get(cv2.CAP_PROP_POS_MSEC) / 1000
        self.count += 1
        self.first = stamp if self.first is None else self.first
        t = stamp - self.first
        if self.count > 1 and not self.last < t < self.last + 60:    # missing or broken
            t = self.last + 1 / self.fps
            self.first = stamp - t
        self.last = t
        return t


def main(path: str, model: str, size_in: int, spots: list, camera: str | None = None,
         target_fps: float = 5.0, record: str | None = None, progress: bool = False) -> None:
    detect, names, about, model_size = load_detector(model, size_in)
    on = "CPU" if "CPUExecution" in about else "GPU"
    cam = Camera.load(camera) if camera else None
    closeup = CloseUp(model_size, cam.movement_masks if cam else None) if model_size else None
    tracker, scene = Tracker(), SceneMonitor()
    clip = cv2.VideoCapture(path)
    source_fps = clip.get(cv2.CAP_PROP_FPS) or 10
    length = max(1.0, clip.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = min(target_fps, source_fps)
    size = int(clip.get(3)), int(clip.get(4))
    shrink = min(1.0, MAX_WIDTH / size[0])
    small = round(size[0] * shrink / 2) * 2, round(size[1] * shrink / 2) * 2
    src = Path(path)
    out = src.with_name(f"{src.stem}_tracks.mp4")
    raw = src.with_name(f"{src.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, small)
    ok, first_frame = clip.read()
    if not ok:
        raise SystemExit(f"Cannot read {path}")
    detect(first_frame)                    # warm up, so it is not timed
    zones = cam.zones_for(*size) if cam else []
    monitor, alerts, recorded, closeups = ZoneMonitor(zones), [], [], []
    clip.set(cv2.CAP_PROP_POS_FRAMES, 0)

    ms = dict(read=0.0, where_to_look=0.0, detector=0.0, light_check=0.0, colours=0.0, tracker=0.0)
    seen, places, n, last = {}, {}, 0, None
    clock = Clock(clip, source_fps)
    now = due = 0.0
    while True:
        a = time.perf_counter()
        while ok := clip.grab():           # skip frames down to the wanted rate
            now = clock.now()
            if now >= due - 0.4 / source_fps:
                break
        if not ok:
            break
        ok, frame = clip.retrieve()
        if not ok:
            break
        due += 1 / fps
        if due <= now:                     # a gap in the recording: carry on from here
            due = now + 1 / fps
        b = time.perf_counter()
        area = closeup.choose(frame, last, tracker.tracks, now) if closeup else None
        w = time.perf_counter()
        det = drop_spots(detect(frame, area), spots)
        if cam:
            det = cam.drop_masked(det)
        last = det
        c = time.perf_counter()
        state = scene.update(frame, now)
        d = time.perf_counter()
        det.looks = describe(frame, det)
        x = time.perf_counter()
        recorded.append((clock.count - 1, now, det, state))
        closeups.append(area)
        tracks = tracker.update(det, now, state)
        e = time.perf_counter()
        for key, dt in zip(ms, (b - a, w - b, c - w, d - c, x - d, e - x)):
            ms[key] += dt * 1000

        new = [z for z in monitor.update(tracks, now, datetime.now()) if z.kind != "exit"]
        alerts += new
        frame = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        for z in zones:
            cv2.polylines(frame, [(z.polygon * shrink).astype(np.int32)], True, (0, 200, 255), 1)
        for k, z in enumerate(alerts[-3:]):
            if now - z.time < 2:
                cv2.putText(frame, f"{z.kind} {z.zone}: {z.group.name.lower()} {z.track_id}",
                            (small[0] // 3, small[1] - 14 - 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (60, 60, 255), 2, cv2.LINE_AA)
        for t in tracks:
            if not t.observed:
                continue
            row = seen.setdefault(t.id, [t, now, 0, 0, 0.0])
            row[2], row[3], row[4] = now, row[3] + 1, row[4] + t.score
            places.setdefault(t.id, []).append(t.box / [*size, *size])
            x1, y1, x2, y2 = (t.box * shrink).round().astype(int).tolist()
            colour = COLOURS[t.group.name]
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, f"{t.group.name.lower()} {t.id}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        cv2.putText(frame, f"{now:.1f}s", (12, small[1] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        n += 1
        if progress:
            print(f"progress {min(1.0, clock.count / length):.4f} {on}", flush=True)
    writer.release()
    if record:                             # lets bench/ids.py replay the tracker in seconds
        part = Path(record).with_suffix(".part")
        part.write_bytes(pickle.dumps({
            "size": size, "frames": recorded, "closeups": closeups,
            "run": {"on": on, "ms": round(ms["detector"] / max(n, 1)), "day": f"{datetime.now():%Y-%m-%d}"}}))
        part.replace(record)

    print(f"\n{about}")
    print(f"{src.name}: {size[0]}x{size[1]}, {n} frames, {now:.0f} s")
    print("ms per frame: " + ", ".join(f"{k} {v / max(n, 1):.1f}" for k, v in ms.items()))
    print(f"\n{'track':>5}  {'type':14}{'from':>7}{'to':>7}{'frames':>8}{'score':>7}")
    for i, (t, first, last, count, score) in sorted(seen.items()):
        kind = names.get(t.class_id, t.group.name.lower())
        print(f"{i:>5}  {kind:14}{first:>6.1f}s{last:>6.1f}s{count:>8}{score / count:>7.2f}")

    if cam:
        print(f"\n{'time':>7}  alert")
        for z in alerts:
            print(f"{z.time:>6.1f}s  {z.kind} {z.zone}: {z.group.name.lower()} {z.track_id}")
        for name, c in monitor.counts.items():
            print(f"{name}: " + ", ".join(f"{v} {g.name.lower()}" for g, v in c.items()))
    still = []
    for i, boxes in places.items():
        b = np.array(boxes)
        height = np.median(b[:, 3] - b[:, 1])
        moved = np.ptp(b[:, 3]) + np.ptp(b[:, 0]) * size[0] / size[1]
        if len(b) >= 20 * fps and moved < 0.5 * height:
            still.append((i, ",".join(f"{v:.4f}" for v in np.median(b, axis=0))))
    if still:
        print("\nNever moved. If one is not a real person or vehicle, add its setting:")
        for i, spot in still:
            print(f"  track {i}: --ignore {spot}")

    done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                           "-crf", "23", "-pix_fmt", "yuv420p", str(out)]).returncode == 0
    raw.unlink() if done else raw.replace(out)
    print(f"\nVideo: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--model", default="LibreYOLO9s.pt", help=".onnx file or LibreYOLO weights")
    p.add_argument("--fps", type=float, default=5.0, help="frames per second to process")
    p.add_argument("--size", type=int, default=640, help="input size (LibreYOLO weights)")
    p.add_argument("--ignore", action="append", default=[], metavar="X1,Y1,X2,Y2",
                   help="false-alarm spot, as fractions of the picture; repeat as needed")
    p.add_argument("--camera", help="JSON file with zones and masks, e.g. cameras/front_road.json")
    p.add_argument("--record", help="save what the detector saw to this file, for bench/ids.py")
    p.add_argument("--progress", action="store_true", help="print how far it is after every frame")
    a = p.parse_args()
    main(a.clip, a.model, a.size, [[float(v) for v in s.split(",")] for s in a.ignore],
         a.camera, a.fps, a.record, a.progress)
