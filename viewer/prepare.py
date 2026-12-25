"""Makes clips ready for the replay site: a recording of what the detector saw, and a
smaller copy of the video that browsers can play.

    python -m viewer.prepare CLIP [CLIP ...] --model ~/libre-v9s-320.onnx
    python -m viewer.prepare CLIP --camera cameras/front_road.json --redo
    python -m viewer.prepare CLIP --model other.onnx --name "Other model"
    python -m viewer.prepare CLIP --model other.onnx --again

Recordings of the default detector lie in viewer/data/, those of any other in a folder with
its name, viewer/data/NAME/CLIP.pkl. The site lets you choose between them, and can run any
model in models/ on a clip that lacks it. --model takes a file, or the name of one in models/.
Everything lands in viewer/data/, which git ignores: it holds camera footage. Frame N of
the copy is frame N of the original, so the site can show exactly what the tracker used.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pickle
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "viewer" / "data"
MAX_WIDTH = 2560
MODELS = ROOT / "models"
NAME = re.compile(r"\w[\w .-]*")
MODEL = "~/libre-v9s-320.onnx"
DEFAULT = "YOLOv9-s"        # what the site calls MODEL


def recording(clip: str, model: str) -> Path:
    return (DATA if model == DEFAULT else DATA / model) / f"{clip}.pkl"


def models(clip: str) -> list[str]:
    """Detectors with a recording of this clip, the default one first."""
    others = sorted(f.parent.name for f in DATA.glob(f"*/{clip}.pkl"))
    return [DEFAULT] * recording(clip, DEFAULT).exists() + others


def files() -> dict[str, Path]:
    """Models this computer can run: every .onnx file in models/, called by its file name."""
    own = Path(MODEL).expanduser()
    return ({DEFAULT: own} if own.is_file() else {}) | {
        f.stem: f for f in sorted(MODELS.glob("*.onnx")) if f.is_file() and NAME.fullmatch(f.stem)}


def source_of(clip: str) -> Path | None:
    """The original video. The site's own copy is smaller and lacks the recorded times."""
    source = Path(json.loads((DATA / f"{clip}.json").read_text()).get("source") or "")
    return source if source.is_file() else None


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
               "--record", str(out), "--progress"]
        said = []
        with subprocess.Popen(cmd + (["--camera", camera] if camera else []), cwd=ROOT, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as run:
            for line in run.stdout:
                if not line.startswith("progress "):
                    said.append(line)
                elif not sys.stdout.isatty():
                    print(line, end="", flush=True)
                else:
                    print(f"  {float(line.split()[1]):.0%}", end="\r", flush=True)
    if run.returncode or not out.exists():
        raise SystemExit(f"{clip.name}: recording failed\n{''.join(said)[-2000:]}")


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
    p.add_argument("--again", action="store_true", help="record again, keep the converted video")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))    # removes temporary files
    model = a.name or (DEFAULT if a.model == MODEL else a.model if a.model in files() else Path(a.model).stem)
    file = files().get(a.model, a.model)
    if not NAME.fullmatch(model):
        p.error("--name: use letters, digits, spaces, dots and dashes")
    DATA.mkdir(exist_ok=True)
    for clip in a.clips:
        clip = clip.expanduser()
        if not clip.is_file():
            raise SystemExit(f"No such video: {clip}")
        name = short_name(clip)
        rec, video, about = recording(name, model), DATA / f"{name}.mp4", DATA / f"{name}.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        camera = a.camera or known_camera(clip)
        if a.redo or a.again or not rec.exists():
            print(f"{name}: running the detector ...", flush=True)
            record(clip, rec, str(file), camera)
        if a.redo or not video.exists() or not about.exists():
            print(f"{name}: converting the video ...", flush=True)
            info = copy_video(clip, video)
            seconds = pickle.loads(rec.read_bytes())["frames"][-1][1]    # real time, gaps included
            about.write_text(json.dumps({**info, "seconds": seconds, "name": name, "camera": camera}))
        known = json.loads(about.read_text())
        if known.get("source") != str(clip.resolve()):
            about.write_text(json.dumps(known | {"source": str(clip.resolve())}))
        print(f"{name}: ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
