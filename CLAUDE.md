# CCTV tracker

Python multi-object tracker (people and vehicles) for 24/7 CCTV, day and night.
**The focus is the tracker: every person and vehicle keeps one ID.** Another project will
use all of it, detection code included, in place of its current tracker. Live streams, MQTT
and alert features belong to that project.
Pairs with a YOLO detector and raises zone alerts (enter, loiter). Owner: Riaan.
`README.md` has the file map and the change history (v2 to v14.5).

## Rules from the owner

- **Before changing project files, present the proposed changes and get confirmation.**
- **Never write code or tune settings for one specific camera.** Everything must apply
  equally to all cameras and follow from the picture itself. Only zones and masks differ
  per camera; they are data, in `cameras/*.json`.
- **Never compensate in code for trees or other scenery detected as a person.** Exclude them
  with zones. Never optimise for one camera to get a score right: admit it when a result is not
  100 %. The integrity of the code matters more than the score.
- **Stationary vehicles must not be tracked** (v14.1: followed inside the tracker, not reported).
- **Someone in a zone when the session starts who does not move is not counted; if they move, they
  are** (v14.3).
- Error costs, worst first: missed person, false alert, repeat alert from an ID change.
  Target: zero false alerts, and an alert within 5 s of someone entering a zone.
- For now, test only on the laptop (Dell Precision 5550, i9, 64 GB, Quadro T2000 4 GB,
  Ubuntu 24.04 in WSL2). No Hailo. RTX 5050 and OptiPlex iGPU come later.
- Detector: `~/libre-v9s-320.onnx` (YOLOv9-s, fixed 320x320 input). Do not commit it. Others are in
  `models/`, which git ignores; the replay site can run them.

## Requirements (owner's original answers)

- Standalone pipeline, not inside Frigate. RTSP and MQTT are the other project's job.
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
- Live RTSP (`example_rtsp.py` untested); more than one camera per process.
- Rules by time or zone: `ZoneRule` supports them, camera files cannot set them.
- Smallest detectable person; OptiPlex and RTX 5050 speed.

## Commands

```
source ~/cctv-env/bin/activate
python -m pytest -q                 # 90 tests, about 40 s
python -m tests.montecarlo 100      # simulated scenes, many random seeds
python -m tests.road 200            # simulated road traffic
python -m bench.run --clips /mnt/c/Users/Riaan/Downloads/Clips --model ~/libre-v9s-320.onnx
PYTHONPATH=. python show_clip.py CLIP --model ~/libre-v9s-320.onnx --camera cameras/front_road.json
```

Judge tracking by IDs, not by alerts: `python -m bench.ids --recordings DIR -v` replays
recordings made with `show_clip.py CLIP ... --record DIR/<label name>.pkl` in seconds. After
changing `adapters/`, record again first. `python -m viewer` replays clips with the tracks
drawn on them, at http://localhost:8765 (see README); its recordings are in `viewer/data/`.
**Compare settings with `--shake 24`**, never on a single replay: one lucky match changes
several switches. Keep a rule only if a range of values helps, and the simulations agree.
The GitHub repository is public: never commit footage, camera names, addresses or logins.

Run tests and both benchmarks before and after every tracking change. Give clips at their
original resolution: the close-up needs the detail.

## How it works

1. `adapters/onnx_yolo.py`: whole picture + overlapping squares (from the picture's
   shape) + one close-up chosen by `adapters/closeup.py`; merges the boxes.
2. `adapters/appearance.py`: clothing-colour signature from the uncovered part of a person.
3. `tracker/tracker.py`: Kalman prediction, then matching stages: strong boxes, weak
   boxes, last-seen place, half-visible people, newcomers. Then `_split_reversed`,
   `_drop_exited`, confirmation (3 hits in 2 s). Vehicles must also have moved
   (`min_travel`); people need not, because a missed person is the worst error.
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

## Tried and removed

- v13's background rule (refuse a person where the picture looks as it did before): it worked, but
  breaks the owner's rule on scenery. Removed in v14; do not bring it back.

No measured benefit:

- Recognising people by clothing after more than 3 s hidden: colours change too much with
  street light.
- Swapping IDs back after a huddle by comparing clothing.
- Close-up "losing interest" in places where it finds nothing.
- Measured in v14.2 with YOLOX-L: keeping hidden people longer than 3 s (more IDs shared between
  people); a lower `shadow_share` (misses a few more people, worse on moving cameras); more room for
  fast walkers in `_out_of_place` (much worse in crowds); a lower `w_look` (VIRAT better, own clips
  slightly worse); starting tracks at 0.40 (hardly finds more people, more repeats).
- Measured in v11 with `--shake`: matching "same place" boxes before all others, and strong
  and weak boxes in one round (both much worse: weak boxes in a crowd are junk); not learning
  clothes that differ (lucky at one value only); a slow clothing memory to swap IDs back.
- Measured in v12: searching less far for missing people whose clothes are unknown. Better on
  MOT17's supplied boxes (+3 IDF1), no gain on real video, and worse in simulated infra-red.

`OC-SORT` path repair and direction cost are still in, but never showed a clear benefit.

## Identity results (5 FPS, `bench/ids.py`)

| 10 clips, 38 people and vehicles | v9 | v10 | v11 | v12 |
|---|---|---|---|---|
| ID switches, clips as recorded | 26 | 14 | 6 | 7 |
| IDF1, clips as recorded | 0.804 | 0.872 | 0.949 | 0.942 |
| ID switches, average of 48 shaken replays | - | 16.1 | 9.9 | 10.9 |
| Extra IDs, shaken | - | 13.5 | 7.5 | 8.6 |
| IDF1, shaken | - | 0.846 | 0.897 | 0.885 |

v12 gives up a little here to stop merging strangers. Local test on the public MOT training
videos at 5 FPS, IDF1, best result of each other tracker (LibreYOLO's versions, defaults):

| | v11 | v12 | ByteTrack | OC-SORT | BoT-SORT |
|---|---|---|---|---|---|
| MOT17 fixed cameras, our detector | 44.7 | 48.1 | 45.6 | 41.7 | 48.0 |
| MOT17 moving cameras, our detector | 42.6 | 44.5 | 34.4 | 34.9 | 51.1 |
| MOT20 dense crowds, our detector | 16.9 | 17.5 | 21.0 | 14.8 | 21.8 |
| MOT17 fixed cameras, supplied boxes | 55.1 | 57.3 | 63.0 | 59.4 | 62.3 |

- The detector (YOLOv9-s at 320) misses about 60 % of the people in MOT17 and 87 % in MOT20.
- Matching a visible person is right 93-98 % of the time; finding someone again after a gap
  is wrong in 28-97 % of cases among strangers, more the longer the gap.
- MOT data and scripts live outside this project, for local tests only. Do not tune on them.

**v13 and v14** (labels extended with two people and earlier sightings on `20261121234816`, so compare
only within this table):

| Shaken replays, new labels | v14 (same code as v12) | v13 |
|---|---|---|
| False tracks | 4.9 | 0.0 |
| ID switches | 10.9 | 10.5 |
| Missed, of 875 | 70.6 | 69.9 |
| IDF1 | 0.876 | 0.898 |

- YOLOX-M (640 input, tested, not adopted): IDF1 57.7 on MOT17 fixed cameras and 48.7 on
  MOT20 (YOLOv9-s: 48.1 and 17.5), and it sees people up to 10 s earlier on our clips. But
  before v13 only 6 of 10 clips had the right alerts (false vehicles, repeats). Its input is
  BGR 0-255 with padding right and below, unlike YOLOv9.

The labels were made by Claude from v10's detections and are not yet confirmed by the owner.
The rules were tuned on these same clips: new footage of groups is the real test.
Object names are visits: someone who leaves and returns a minute later is a new object.
Remaining errors, worst first:

- `Front_Road`: the group breaking up at 112-116 s; now and then the walk at 57-61 s.
- `20261122000002` at 22 s: someone walks in past a man standing at the picture's edge and
  takes his ID. `20261122000120` at 42 s: one box around three people hands its ID on. Both
  are infra-red, where clothing colours do not help.
- `622-front_road`: hidden beside, not behind, a friend for 7 s, new ID.
- `20261121234816`: two people in white, far off in the glare from 42 s, are never tracked.

## Alerts and open problems (v9, 5 FPS)

Counts in `bench/clips.json` were made by eye from the video; the owner has not confirmed
them yet. Since v14.3 people who stand still from the first moment are left out. In
`*20261121234906.mp4` two more people stand right on the zone's edge, far away; they are not counted.
In v9, with the older counts, 10 of 10 clips were exactly right (v8: 9). All settings were tuned on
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
- **The 200 ms limit is on hold (owner, 2026-12-23): choose for accuracy first.** When it
  returns, it is for detection only, not for reading, tracking or alerts. Detector on the laptop, one clip at a time: 180-200 ms per frame at 5120x1440,
  127-139 ms at 2688x1520. Runs in parallel show far higher times.
  Untried idea: export the model with batch input and run all views in one call.
- `example_rtsp.py` has not been tested on a live camera.
- `pavement zone` of the front road (once `near_side`) has never had anyone in it; no rain, or long quiet clips tested.

## Next steps

1. Larger detectors, judged on accuracy (YOLOX-L and X, other LibreYOLO and RF-DETR sizes).
   An RTX 5050 is ready for this, but wait for the owner's go-ahead.
2. Finding people again after a gap: fewer wrong matches among strangers.
3. Batch input for the detector (tested, about 2.5 times faster, same results; not merged).
