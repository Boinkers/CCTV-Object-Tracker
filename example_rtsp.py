"""Wire one live camera: RTSP -> detector -> tracker -> zones.

    python example_rtsp.py rtsp://user:pass@camera/stream model.onnx cameras/front_road.json
"""
import sys
import time

import cv2

from adapters.appearance import describe
from adapters.background import Background
from adapters.closeup import CloseUp
from adapters.onnx_yolo import OnnxYolo
from analytics.camera import Camera
from analytics.zones import ZoneMonitor
from tracker import SceneMonitor, Tracker

FPS = 5


def main(url: str, model: str, camera: str) -> None:
    detector, tracker, scene = OnnxYolo(model), Tracker(), SceneMonitor()
    background = Background()
    cam = Camera.load(camera)
    closeup = CloseUp(min(detector.size), cam.movement_masks)
    zones = last = None
    stream, due = cv2.VideoCapture(url), 0.0
    while True:
        ok, now = stream.grab(), time.monotonic()
        if not ok:                          # camera offline: try again
            stream.release()
            time.sleep(1)
            stream = cv2.VideoCapture(url)
            continue
        if now < due:
            continue
        due = now + 1 / FPS
        ok, frame = stream.retrieve()
        if not ok:
            continue
        if zones is None:
            zones = ZoneMonitor(cam.zones_for(frame.shape[1], frame.shape[0]))
        det = cam.drop_masked(detector(frame, closeup.choose(frame, last, tracker.tracks, now)))
        det.looks, last = describe(frame, det), det
        det.past = background.compare(frame, det, now)
        for event in zones.update(tracker.update(det, now, scene.update(frame, now)), now):
            print(event, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
