"""Runs every labelled clip and compares "enter" alerts with the true counts.

    python -m bench.run --clips /mnt/c/Users/Riaan/Downloads/Clips --model ~/libre-v9s-320.onnx

Uses show_clip.py itself, so it measures what a user would see.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_alerts(text: str) -> list[tuple[str, str, str, str]]:
    """(time, zone, kind, id) of every "enter" line show_clip.py prints. Zone names may have spaces."""
    return re.findall(r"([\d.]+)s  enter (.+): (person|vehicle) (\d+)", text)


def count(alerts) -> tuple[dict[str, int], int]:
    """(time, zone, kind, id) of every "enter" -> alerts per kind, and alerts for someone
    moving on into another zone. Those are not a new person; a repeat in one zone is wrong."""
    per_zone = Counter((kind, i, zone) for _, zone, kind, i in alerts)
    got = {"person": 0, "vehicle": 0}
    for kind, i in {(k, i) for k, i, _ in per_zone}:
        got[kind] += max(n for (k, j, _), n in per_zone.items() if (k, j) == (kind, i))
    return got, len(alerts) - sum(got.values())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--only", default="", help="run clips whose name contains this")
    a = p.parse_args()
    wrong = 0
    print(f"{'clip':>26}  {'people':>10}  {'vehicles':>10}  ms/frame  alert times")
    for c in json.loads((ROOT / "bench" / "clips.json").read_text()):
        if a.only not in c["clip"]:
            continue
        found = [f for f in a.clips.glob(c["clip"]) if "_tracks" not in f.name]
        if not found:
            print(f"{c['clip'][-26:]:>26}  not found")
            continue
        out = ROOT / "bench" / "output"
        out.mkdir(exist_ok=True)
        link = out / f"{Path(c['clip']).stem.lstrip('*')}.mp4"
        link.unlink(missing_ok=True)
        link.symlink_to(found[0].resolve())
        text = subprocess.run(
            [sys.executable, "show_clip.py", str(link), "--model", a.model,
             "--camera", f"cameras/{c['camera']}.json"],
            cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": "."},
            capture_output=True, text=True).stdout
        link.unlink()
        alerts = read_alerts(text)
        got, moved = count(alerts)
        ok = got == {"person": c["people"], "vehicle": c["vehicles"]}
        wrong += not ok
        ms = sum(float(v) for v in re.findall(r"[a-z_]+ ([\d.]+)", re.search(r"ms per frame: (.*)", text)[1]))
        print(f"{c['clip'][-26:]:>26}  {got['person']:>4} of {c['people']:<2}  {got['vehicle']:>4} of "
              f"{c['vehicles']:<2}  {ms:>8.0f}  {' '.join(a[0] for a in alerts)}{f'   ({moved} into a second zone)' if moved else ''}{'' if ok else '   <-- WRONG'}", flush=True)
    print(f"\n{wrong} clip(s) wrong. Annotated videos are in bench/output/")
    return wrong


if __name__ == "__main__":
    sys.exit(main())
