# CCTV tracker

Python multi-object tracker (people and vehicles) for 24/7 CCTV, day and night.
Pairs with a YOLO detector and raises zone alerts (enter, loiter). Owner: Riaan.
`README.md` has the file map and the change history (v2 to v9).

## Rules from the owner

- **Before changing project files, present the proposed changes and get confirmation.**
- **Never write code or tune settings for one specific camera.** Everything must apply
  equally to all cameras and follow from the picture itself. Only zones and masks differ
  per camera; they are data, in `cameras/*.json`.
- Error costs, worst first: missed person, false alert, repeat alert from an ID change.
  Target: zero false alerts, and an alert within 5 s of someone entering a zone.
- For now, test only on the laptop (Dell Precision 5550, i9, 64 GB, Quadro T2000 4 GB,
  Ubuntu 24.04 in WSL2). No Hailo. RTX 5050 and OptiPlex iGPU come later.
- Detector: `~/libre-v9s-320.onnx` (YOLOv9-s, fixed 320x320 input). Do not commit it.

## Requirements (owner's original answers)

- Standalone pipeline: reads RTSP directly, publishes alerts over MQTT. Not inside Frigate.
- Detectors: LibreYOLO and RF-DETR, all sizes, to be benchmarked against each other.
- Classes: all people and all vehicles. Up to 15 objects at once. Smallest person that
  matters: unknown, to be measured.
- Cameras: mixed brands (Hikvision, Dahua, ...), infra-red, colour and low light. Expect
  headlight glare, motion blur, insects, rain and lights switching on. The camera's IR
  signal may be missing, then infer it from the picture.
- Low resolution and low FPS up to medium resolution and higher FPS; frame rate steady.
- Mostly fixed cameras, one dual-lens panorama. PTZ and ground-plane calibration later.
- Hidden for up to 3 s keeps the ID. One camera only: no re-identification across cameras.
- Outputs: zone intrusion and loitering; stricter rules by time or zone if possible.
- Hardware later: OptiPlex with iGPU and a PC with an RTX 5050, used only for detection.
  Number of streams: whatever the hardware can carry. Tracker time budget: to be measured.

Not built or not proven yet:

- Benchmark of detectors: only YOLOv9-s at 320 has been run. `from_rfdetr` exists, but
  `show_clip.py` and `bench/run.py` cannot run RF-DETR.
- MQTT; live RTSP (`example_rtsp.py` untested); more than one camera per process.
- Rules by time or zone: `ZoneRule` supports them, camera files cannot set them.
- Smallest detectable person; OptiPlex and RTX 5050 speed.

## Commands

```
source ~/cctv-env/bin/activate
python -m pytest -q                 # 60 tests, about 25 s
python -m tests.montecarlo 100      # simulated scenes, many random seeds
python -m tests.road 200            # simulated road traffic
python -m bench.run --clips /mnt/c/Users/Riaan/Downloads/Clips --model ~/libre-v9s-320.onnx
PYTHONPATH=. python show_clip.py CLIP --model ~/libre-v9s-320.onnx --camera cameras/front_road.json
```

Run tests and the benchmark before and after every tracking change. Give clips at their
original resolution: the close-up needs the detail.

## How it works

1. `adapters/onnx_yolo.py`: whole picture + overlapping squares (from the picture's
   shape) + one close-up chosen by `adapters/closeup.py`; merges the boxes.
2. `adapters/appearance.py`: clothing-colour signature from the uncovered part of a person.
3. `tracker/tracker.py`: Kalman prediction, then matching stages: strong boxes, weak
   boxes, last-seen place, half-visible people, newcomers. Then `_split_reversed`,
   `_drop_exited`, confirmation (3 hits in 2 s).
4. `analytics/zones.py`: alerts. Hides ID changes: someone who vanished beside others and
   reappears there within 60 s is the same visit; each vanished person excuses one newcomer.

## Facts that cost time to find

- `libre-v9s-320.onnx` stores boxes as centre + size. LibreYOLO's own ONNX loader expects
  corners and silently drops nearly everything. `OnnxYolo` detects the layout; use it.
- `rfdetr` numbers "person" as 1, LibreYOLO as 0. Match classes by name.
- Cameras drop frames at night, so use the recording's timestamps, never frame counts.
- A box around partly hidden vehicles jumps; `blocked_noise` stops that teaching false speeds.
- 15 FPS gave no better tracking than 5 FPS, at three times the cost. 5 FPS is the default.
- Any test scorer must skip moments when two objects coincide, or it reports false swaps.

## Tried and removed (no measured benefit)

- Recognising people by clothing after more than 3 s hidden: colours change too much with
  street light.
- Swapping IDs back after a huddle by comparing clothing.
- Close-up "losing interest" in places where it finds nothing.

`OC-SORT` path repair and direction cost are still in, but never showed a clear benefit.

## Results and open problems (v9, 5 FPS)

Counts in `bench/clips.json` were made by eye from the video; the owner has not confirmed
them yet. 10 of 10 clips are exactly right (v8: 9), nobody was missed. All settings were tuned on
the Front Road clips, so new cameras are the real test.

- Zone edges: someone within 5% of their height of an edge alerts only after 2 s. This
  removed two false pavement alerts; one real alert came at 2.4 s instead of 0.6 s. The 5%
  rests on one measured dip of about 1%, so watch it on new cameras.
- Shadows on the white wall (`*20261122000120.mp4`) no longer alert: the wall is outside the
  intersection zones. Shadows inside a zone could still alert.
- Movement masks changed no alert in these clips; their benefit is unproven.
- `*20261121234816.mp4`: man in white in street-light glare alerts about 5 s after he
  appears. Lower night exposure or WDR on the camera may help more than code.
- IDs still swap when several people hug or overlap for long; zone alerts hide this.
- Too slow on the laptop: about 210 ms per frame at 5120x1440 (estimate; detector median
  180), 150 ms at 2688x1520, 91 ms at 640x480. The limit at 5 FPS is 200 ms for ALL cameras
  together. Measure one clip at a time: runs in parallel show far higher times.
  Untried idea: export the model with batch input and run all views in one call.
- `example_rtsp.py` has not been tested on a live camera.
- `near_side` zone has never had anyone in it; no rain, or long quiet clips tested.

## Next steps

1. Speed up the detector: export with batch input and run all views in one call.
2. Benchmark LibreYOLO and RF-DETR sizes against each other (needs RF-DETR in the benchmark).
3. Test live RTSP, then publish alerts over MQTT to Home Assistant (standalone pipeline,
   not inside Frigate).
