"""Makes clips ready for the replay site: a recording of what the detector saw, and a
smaller copy of the video that browsers can play.

    python -m viewer.prepare CLIP [CLIP ...] --model ~/libre-v9s-320.onnx
    python -m viewer.prepare CLIP --camera cameras/front_road.json --redo
    python -m viewer.prepare CLIP --model other.onnx --name "Other model"

Recordings of the default detector lie in viewer/data/, those of any other in a folder with
its name, viewer/data/NAME/CLIP.pkl. The site lets you choose between them.
Everything lands in viewer/data/, which git ignores: it holds camera footage. Frame N of
the copy is frame N of the original, so the site can show exactly what the tracker used.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "viewer" / "data"
MAX_WIDTH = 2560
MODEL = "~/libre-v9s-320.onnx"
DEFAULT = "YOLOv9-s"        # what the site calls MODEL


def recording(clip: str, model: str) -> Path:
    return (DATA if model == DEFAULT else DATA / model) / f"{clip}.pkl"


def models(clip: str) -> list[str]:
    """Detectors with a recording of this clip, the default one first."""
    others = sorted(f.parent.name for f in DATA.glob(f"*/{clip}.pkl"))
    return [DEFAULT] * recording(clip, DEFAULT).exists() + others


def short_name(clip: Path) -> str:
    """The recording time if the file name ends in one, else its last words."""
    stem = clip.stem
    if m := re.search(r"_(20\d{12})$", stem):
        return m[1]
    return re.sub(r"[^\w-]+", "_", re.sub(r"^\d+(\.\d+){3}_", "", stem))


def known_camera(clip: Path) -> str | None:
    for c in json.loads((ROOT / "bench" / "clips.json").read_text()):
        if fnmatch.fnmatch(clip.name, c["clip"]):
            return f"cameras/{c['camera']}.json"
    return None


def record(clip: Path, out: Path, model: str, camera: str | None) -> None:
    with tempfile.TemporaryDirectory() as d:              # show_clip writes beside its input
        link = Path(d) / f"clip{clip.suffix}"
        link.symlink_to(clip.resolve())
        cmd = [sys.executable, "show_clip.py", str(link), "--model", str(Path(model).expanduser()),
               "--record", str(out)]
        done = subprocess.run(cmd + (["--camera", camera] if camera else []), cwd=ROOT,
                              capture_output=True, text=True)
    if done.returncode or not out.exists():
        raise SystemExit(f"{clip.name}: recording failed\n{done.stderr[-2000:]}")


def copy_video(clip: Path, out: Path) -> dict:
    """Decodes with OpenCV, as the tracker does, so frame numbers agree."""
    v = cv2.VideoCapture(str(clip))
    fps = v.get(cv2.CAP_PROP_FPS) or 10
    w, h = int(v.get(3)), int(v.get(4))
    s = min(1.0, MAX_WIDTH / w)
    size = round(w * s / 2) * 2, round(h * s / 2) * 2
    part = out.with_suffix(".part.mp4")
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "22", "-g", "10", "-bf", "0", "-pix_fmt", "yuv420p",
         "-threads", "4", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    n = 0
    while True:
        ok, frame = v.read()
        if not ok:
            break
        enc.stdin.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"{clip.name}: ffmpeg failed")
    part.replace(out)
    return {"fps": fps, "frames": n, "size": [w, h]}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--name", help="what the site calls the model; default: its file name")
    p.add_argument("--camera", help="zones and masks; found by itself for the benchmark clips")
    p.add_argument("--redo", action="store_true", help="record and convert again")
    a = p.parse_args()
    model = a.name or (DEFAULT if a.model == MODEL else Path(a.model).stem)
    if not re.fullmatch(r"\w[\w .-]*", model):
        p.error("--name: use letters, digits, spaces, dots and dashes")
    for clip in a.clips:
        name = short_name(clip)
        rec, video, about = recording(name, model), DATA / f"{name}.mp4", DATA / f"{name}.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        camera = a.camera or known_camera(clip)
        if a.redo or not rec.exists():
            print(f"{name}: running the detector ...", flush=True)
            record(clip, rec, a.model, camera)
        if a.redo or not video.exists() or not about.exists():
            print(f"{name}: converting the video ...", flush=True)
            info = copy_video(clip, video)
            seconds = pickle.loads(rec.read_bytes())["frames"][-1][1]    # real time, gaps included
            about.write_text(json.dumps({**info, "seconds": seconds, "name": name, "camera": camera}))
        print(f"{name}: ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
