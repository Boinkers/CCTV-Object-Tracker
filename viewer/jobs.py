"""Runs a detector over a clip in the background, one at a time, for the replay site."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

from .prepare import ROOT, files, recording, source_of


class Job:
    """The run that is going on, or the last one."""

    def __init__(self):
        self.lock, self.process = threading.Lock(), None
        self.state = {"state": "none"}

    def start(self, clip: str, model: str, camera: str | None) -> str | None:
        """Returns why it cannot start, or None."""
        source, file = source_of(clip), files().get(model)
        if source is None:
            return "The original video was not found. Run prepare on it again."
        if file is None:
            return f"The model file of {model} was not found."
        cmd = [sys.executable, "-u", "-m", "viewer.prepare", str(source), "--model", str(file),
               "--name", model, *(["--camera", camera] if camera else [])]
        if recording(clip, model).exists():
            cmd.append("--again")          # the old result stays until the new one is complete
        with self.lock:
            if self.state["state"] == "running":
                return f"{self.state['model']} is still running on {self.state['clip']}."
            self.process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            self.state = {"state": "running", "clip": clip, "model": model, "done": 0.0,
                          "left": None, "on": None}
        threading.Thread(target=self._follow, args=(self.process, self.state), daemon=True).start()
        return None

    @staticmethod
    def _follow(process, state: dict) -> None:
        said, first = [], None
        for line in process.stdout:
            word, *rest = line.split() or [""]
            if word != "progress":
                said.append(line)
                continue
            done, now = float(rest[0]), time.monotonic()
            first = first or (now, done)
            left = (now - first[0]) * (1 - done) / (done - first[1]) if done > first[1] else None
            state |= {"done": done, "left": left, "on": rest[1]}
        failed = process.wait()
        if state["state"] == "running":
            state |= {"state": "failed" if failed else "ready", "error": "".join(said)[-1500:]}

    def stop(self) -> None:
        with self.lock:
            if self.state["state"] == "running":
                self.state["state"] = "stopped"
                os.killpg(self.process.pid, signal.SIGTERM)     # prepare then removes its own files
                try:
                    self.process.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
