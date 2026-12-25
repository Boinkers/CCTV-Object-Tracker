"""Makes clips ready for the replay site: a recording of what the detector saw, and the
video in a file that browsers can play, with the very pictures the detector was given.

    python -m viewer.prepare CLIP [CLIP ...] --model ~/libre-v9s-320.onnx
    python -m viewer.prepare FOLDER --camera cameras/front_road.json      # every video in it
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
MODELS = ROOT / "models"
VIDEOS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".mpg", ".mpeg", ".webm"}
NAME = re.compile(r"\w[\w .-]*")
MODEL = "~/libre-v9s-320.onnx"
DEFAULT = "YOLOv9-s"        # what the site calls MODEL


class Failed(SystemExit):
    """One video could not be prepared; others still can."""


def videos(given: list[Path]) -> list[Path]:
    """The videos meant by these files and folders. Of a folder: those directly in it, without
    the drawn-on copies show_clip.py makes."""
    out = []
    for path in (p.expanduser() for p in given):
        if path.is_dir():
            found = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in VIDEOS
                           and not f.name.startswith(".") and not f.stem.endswith("_tracks"))
            if not found:
                raise SystemExit(f"No videos in this folder: {path}")
            out += found
        elif path.is_file():
            out.append(path)
        else:
            raise SystemExit(f"No such video or folder: {path}")
    return list(dict.fromkeys(out))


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
    """The original video. The site's own copy lacks the recorded times."""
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
        raise Failed(f"{clip.name}: recording failed\n{''.join(said)[-2000:]}")


def repack(clip: Path, out: Path, fps: float, frames: int) -> bool:
    """Puts the original, untouched pictures in a file browsers play: what you see is what the
    model got. False if that cannot be done with frame N staying frame N."""
    try:
        codec, delay = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,has_b_frames",
             "-of", "csv=p=0", str(clip)], capture_output=True, text=True, check=True).stdout.split()[0].split(",")[:2]
        if codec not in ("hevc", "h264") or delay != "0":
            return False
        with tempfile.TemporaryDirectory(dir=out.parent) as d:
            raw = Path(d) / f"raw.{codec}"           # drops the camera's own, uneven times
            ff = ["ffmpeg", "-y", "-loglevel", "error"]
            subprocess.run([*ff, "-i", str(clip), "-map", "0:v:0", "-c", "copy", "-f", codec, str(raw)],
                           check=True, capture_output=True)
            subprocess.run([*ff, "-framerate", str(fps), "-i", str(raw), "-c", "copy",
                            "-bsf:v", f"setts=pts=N/({fps}*TB):dts=N/({fps}*TB)", "-video_track_timescale", "90000",
                            "-tag:v", "hvc1" if codec == "hevc" else "avc1", "-movflags", "+faststart", str(out)],
                           check=True, capture_output=True)
    except (subprocess.CalledProcessError, IndexError, ValueError):
        return False
    v, n = cv2.VideoCapture(str(out)), 0
    while v.grab():
        n += 1
    return n == frames


def recompress(clip: Path, out: Path, fps: float, size: tuple[int, int]) -> None:
    """For any other video: a copy of full size that looks nearly the same."""
    v, even = cv2.VideoCapture(str(clip)), (size[0] // 2 * 2, size[1] // 2 * 2)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{even[0]}x{even[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "16", "-g", "10", "-bf", "0", "-pix_fmt", "yuv420p",
         "-threads", "4", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    while (got := v.read())[0]:
        enc.stdin.write(got[1][:even[1], :even[0]].tobytes())
    enc.stdin.close()
    if enc.wait():
        raise Failed(f"{clip.name}: ffmpeg failed")


def copy_video(clip: Path, out: Path) -> dict:
    """Counts frames with OpenCV, as the tracker does, so frame numbers agree."""
    v = cv2.VideoCapture(str(clip))
    fps, size, n = v.get(cv2.CAP_PROP_FPS) or 10, (int(v.get(3)), int(v.get(4))), 0
    while v.grab():
        n += 1
    part = out.with_suffix(".part.mp4")
    exact = repack(clip, part, fps, n)
    if not exact:
        recompress(clip, part, fps, size)
    part.replace(out)
    return {"fps": fps, "frames": n, "size": list(size), "exact": exact}


def prepare(clip: Path, model: str, file: str, camera: str | None, redo: bool, again: bool) -> None:
    name = short_name(clip)
    rec, video, about = recording(name, model), DATA / f"{name}.mp4", DATA / f"{name}.json"
    source = source_of(name) if about.exists() else None
    if source and source.stat().st_size != clip.stat().st_size:
        raise Failed(f"{clip.name}: the site already has another video called {name}, {source}. Rename one.")
    rec.parent.mkdir(parents=True, exist_ok=True)
    camera = camera or known_camera(clip)
    if redo or again or not rec.exists():
        print(f"{name}: running the detector ...", flush=True)
        record(clip, rec, file, camera)
    if redo or not video.exists() or not about.exists() or "exact" not in about.read_text():
        print(f"{name}: converting the video ...", flush=True)
        info = copy_video(clip, video)
        seconds = pickle.loads(rec.read_bytes())["frames"][-1][1]    # real time, gaps included
        about.write_text(json.dumps({**info, "seconds": seconds, "name": name, "camera": camera}))
    known = json.loads(about.read_text())
    if known.get("source") != str(clip.resolve()):
        about.write_text(json.dumps(known | {"source": str(clip.resolve())}))
    print(f"{name}: ready", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="videos, or folders with videos")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--name", help="what the site calls the model; default: its file name")
    p.add_argument("--camera", help="zones and masks, for all these videos; found by itself for the benchmark clips")
    p.add_argument("--redo", action="store_true", help="record and convert again")
    p.add_argument("--again", action="store_true", help="record again, keep the converted video")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))    # removes temporary files
    model = a.name or (DEFAULT if a.model == MODEL else a.model if a.model in files() else Path(a.model).stem)
    file = files().get(a.model, a.model)
    if not NAME.fullmatch(model):
        p.error("--name: use letters, digits, spaces, dots and dashes")
    DATA.mkdir(exist_ok=True)
    clips, failed = videos(a.clips), []
    for k, clip in enumerate(clips, 1):
        if len(clips) > 1:
            print(f"[{k} of {len(clips)}] {clip.name}", flush=True)
        try:
            prepare(clip, model, str(file), a.camera, a.redo, a.again)
        except Failed as e:
            if len(clips) == 1:
                raise
            print(e, flush=True)
            failed.append(clip.name)
    if failed:
        print(f"\n{len(clips) - len(failed)} of {len(clips)} ready. Failed: {', '.join(failed)}", flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
