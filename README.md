# Day/night CCTV tracker

Multi-object tracker for people and vehicles. Works with any detector that gives
boxes, scores and classes. The core needs only NumPy and SciPy.

```
pip install numpy scipy pytest
python -m pytest                   # unit and scene tests
python -m tests.montecarlo 200     # every scene over many random seeds
python show_clip.py clip.mp4 --model model.onnx --camera cameras/front_road.json
```

Run commands from this folder.

| File | Purpose |
|---|---|
| `tracker/config.py` | Every tunable number |
| `tracker/kalman.py` | Motion filter, velocities per second |
| `tracker/matching.py` | Overlap and assignment |
| `tracker/look.py` | Compares clothing signatures |
| `tracker/scene.py` | Colour / low-light / IR detection |
| `tracker/tracker.py` | Matching stages and track lifecycle |
| `adapters/detections.py` | LibreYOLO and RF-DETR input |
| `adapters/onnx_yolo.py` | Runs exported `.onnx` models: YOLOv9, YOLOX, RT-DETR |
| `models/` | Put model files here for the replay site |
| `adapters/closeup.py` | Picks one small area per frame to look at again |
| `adapters/appearance.py` | Clothing colours, to keep people apart |
| `analytics/camera.py`, `cameras/*.json` | Zones and masks of each camera |
| `analytics/zones.py` | Intrusion, loitering, unique counts |
| `bench/ids.py`, `bench/labels/` | Scores identities: does everyone keep one ID? |
| `bench/run.py`, `bench/clips.json` | Scores zone alerts |
| `viewer/` | Local website to replay clips with the tracking drawn on top |

## Rules for using it

- One `Tracker` per camera, or per lens of a dual-lens camera.
- Call `update()` for every processed frame, even with no detections.
- Set the detector's confidence to about 0.05-0.10. Higher discards the weak
  boxes used to follow people through dim areas.
- `Tracker.update()` also returns tracks that are briefly hidden; check `observed`.
- Vehicles are returned once they have moved, never while they have only stood still.
- Below 2 FPS a track may not be confirmed.

All thresholds are starting points tuned on simulated scenes, not real footage.

## Test results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="IDF1 scores of this tracker and the best other tracker for each detector. The table below has every value." src="docs/results-light.svg">
</picture>

IDF1 of v14.6: how well people keep their own ID, 100 is perfect. Each cell
is this tracker / the best other tracker, both on the same detections.

| Detector | Frames | MOT17 fixed | MOT17 moving | MOT20 crowds |
|---|---|---|---|---|
| YOLOv9-s | 5 per second | 45.9 / 48.7 | 44.3 / 51.3 | 17.4 / 21.4 |
| YOLOv9-c | 5 per second | 54.7 / 57.1 | 47.3 / 57.7 | 21.0 / 27.1 |
| YOLOX-M | 5 per second | 57.7 / 57.5 | 46.4 / 56.6 | 48.8 / 50.3 |
| **YOLOX-L** | 5 per second | 59.9 / 59.3 | 47.7 / 58.9 | 42.8 / 45.2 |
| RT-DETR-R101 | 5 per second | 53.6 / 55.5 | 45.1 / 56.5 | 21.2 / 37.9 |
| YOLOv9-c | every | 56.4 / 56.2 | 54.9 / 58.9 | 27.0 / 31.2 |
| **YOLOX-L** | every | 61.3 / 56.0 | 54.5 / 57.4 | 46.8 / 46.1 |

- "Best other" is the highest of eight setups of ByteTrack, OC-SORT and BoT-SORT with their default
  settings. On moving cameras that is always BoT-SORT with its camera-movement correction, which
  this tracker does not have.
- Since version 14 YOLOv9-s aims its close-up better. That finds more distant people on VIRAT, but its
  score on MOT17 fixed cameras went from 47.5 to 45.9.
- YOLOX-L is the detector chosen for tuning.

## Changes in v2

- Tracks end once a vehicle or person has had time to leave the picture
  (`_drop_exited`). This needs `frame_size`: `from_libreyolo` sets it, and
  `from_rfdetr` now requires it.
- Vehicles cannot match a detection that means an instant U-turn (`can_flip`).
- Boxes with a nearer object in front are trusted less (`blocked_noise`).
- A zone visit ends when its owner leaves the picture, so the next arrival counts.
- `python -m tests.road 200` measures these cases.

## Changes in v3

- `_split_reversed`: a moving vehicle whose track suddenly travels the other way
  is a different vehicle. The old ID returns to where it was, the new one gets
  its own. Covers one box sliding between passing cars, and exits behind trees.
- `tests/data/` holds detector boxes from a real clip as a permanent test.
- `show_clip.py` uses YOLOv9-s at 640 unless told otherwise.

## Changes in v4

- `adapters/onnx_yolo.py` runs exported `.onnx` models directly and recognises
  both box layouts (corners, or centre plus size).
- `tiles=N` also checks N overlapping squares, for wide panoramas.
- `show_clip.py` takes `--model`, `--tiles` and `--size`. `try_clip.py` is gone.

## Changes in v5

- A fast vehicle can no longer be matched to a box behind it, even for one frame.
- People found again after a gap must be within walking or jogging reach.
- With `tiles`, small boxes from the shrunken whole picture only count where no
  square found anything. They were often one box around two people.
- ONNX threads no longer spin while idle. CUDA is used if `onnxruntime-gpu` works.
- Known limit: IDs still swap when several people stand close together.

## Changes in v6

- Clothing colours help decide who is who. Set `det.looks = describe(frame, det)`
  before `Tracker.update()`. Ignored on infra-red pictures.
- `drop_spots(det, spots)` and `show_clip.py --ignore x1,y1,x2,y2` remove
  detections that sit exactly on a known false-alarm spot. People walking past
  the spot still count. `show_clip.py` suggests spots for things that never moved.
- A newcomer mostly on top of a known person needs 8 hits instead of 3.
- One box around two people who each have their own box is dropped.
- Known limit: people hidden for more than 3 s get a new ID, and swaps can still
  happen when several people overlap for a long time.

## Changes in v7

- `show_clip.py --camera cameras/front_road.json` applies zones and masks, draws the zones,
  and lists the alerts the clip would have raised.
- No repeat "enter" alert for a person who vanishes beside others and reappears
  beside them within 60 s, or who steps out and back in within 30 s. Each vanished
  person excuses one newcomer at most, so real arrivals still alert.

## Changes in v8

Nothing here is set per camera. Only zones and masks differ, because they are drawn
for each view.

- Squares are worked out from the picture's shape (`squares()`); `--tiles` is gone.
- `adapters/closeup.py` looks again, in full detail, at one small moving spot per
  frame. It needs the original resolution, so give `show_clip.py` the original file.
- `--fps` (default 5) sets how many frames per second are processed.
- A person whose legs vanish or reappear keeps their ID (`_match_parts`).
- Known limit: a person's shadow on a wall can look like a person. Keep walls out
  of the zones, or mask them.

## Changes in v9

- Someone at the very edge of a zone (closer than 5% of their height) only alerts
  after staying 2 s; clearly inside alerts at once. Zone edges along the picture's border
  do not count as edges. Same rule for every camera: `edge`, `edge_s` in `ZoneMonitor`.
- `movement_masks` in a camera file: areas such as trees where the close-up ignores
  movement. People and vehicles there are still detected. No effect on pictures too small
  for a close-up, such as 640x480.
- `cameras/intersection.json`: zones and masks of the intersection camera.
- The benchmark counts someone who moves on into a second zone once, and lists those
  extra alerts separately. A repeat alert in the same zone still counts as wrong.

## Changes in v10

- Fixed: a close-up of someone behind could delete the clear box of the person in front,
  whose track then ended. A close-up no longer replaces anything much bigger than itself.
- `bench/ids.py` scores identities against hand-made labels. Alerts hide ID changes, so
  ten right clips in `bench/run.py` say little about the tracking.
- `show_clip.py --record FILE` saves detections, so the tracker can be replayed in seconds.
- `viewer/`: replay site with play, pause, stepping, a timeline per ID and a list of mistakes.

## Changes in v11

- Someone hidden behind a friend for up to 60 s keeps their ID when they come out beside
  that friend. Clothes and the place next to the friend decide between several candidates.
- Head or feet must stay where expected (`place_max`), so a track no longer jumps onto a
  neighbour's box when its own box fails for a moment.
- A weak box much narrower or wider than the person is ignored (`max_width_ratio`).
- Upper and lower clothing are compared separately (`tracker/look.py`): a visible jacket is
  enough. Clothes weigh more (`w_look`).
- `bench/ids.py --shake 24` scores many slightly changed copies of every clip.

## Changes in v12

- An old ID is only given back to someone who was hidden behind a friend, both when they
  vanished and when they came out (`hidden_share`). In v11, standing near a friend was
  enough, which gave strangers in busy streets each other's IDs.

## Changes in v13

- Added a rule that refused background such as leaves as a person. Removed again in v14.

## Changes in v14

- Removed v13's background rule, with `adapters/background.py` and `det.past`. The tracker does
  not work around scenery: exclude trees, posts and the like with zones. Scenery that the
  detector takes for a person can get a track again; zones keep it from raising an alert.
  If your code sets `det.past`, delete that line.

## Changes in v14.1

- A vehicle is reported only once it has moved about a third of its height (`min_travel`), so
  parked vehicles no longer appear or alert. They are still followed inside the tracker, and
  reported soon after they drive off. People are always reported, standing still or not.
- Two things do not count as moving: one side of the box shifting because something passes in
  front, and a single sudden jump, when an ID hops between vehicles parked side by side.
- A vehicle that drives in and parks stays reported, so loitering alerts still work.
- On VIRAT videos, labelled parked vehicles reported fell from 103 to 3 of 118. All 91 moving
  ones that were tracked are still reported, up to 1.4 s later on our own clips.
- People's tracks are unchanged, so the MOT scores above still hold. The later start costs 1 to 3 more
  missed sightings of 875 on our own clips; IDF1 stays within 0.3 points for the four detectors tested.
- Known limits: in packed car parks and bicycle racks an ID can hop more than once and still be
  reported. A vehicle parked inside a zone raises an "enter" alert when it drives off.

## Changes in v14.2

- Someone who comes back where they were last seen (within `look_veto_near`, 0.3 of their height)
  keeps their ID even if their clothes look somewhat different, as light and glare can do. Until
  now one missed frame was enough to refuse them. A wholly different outfit still gets a new ID.
- With YOLOX-L at 5 per second, 6 of our 10 clips have correct alerts (5 before) and IDF1 rises from
  82.6 to 83.6. ID changes: VIRAT tuning videos 111 to 107, MOT17 fixed cameras 96 to 93, MOT20 1486
  to 1462, MOT17 moving cameras 486 to 493. The table above still shows version 14.
- The replay site has a list of models to compare. It picks up any model file put in `models/`, and
  can run it on a clip.
- `OnnxYolo` also runs YOLOX and RT-DETR, which it recognises from LibreYOLO's own export details.
- Known problem: two people passing behind a pole can still cause an extra ID.

## Changes in v14.3

- Someone standing in a zone when tracking starts, first seen within a second (`start_s`), raises no
  alert and is not counted for as long as they stand still, even if their ID changes. Once they have
  moved half their height (`min_travel`) they count like anyone, also if that takes them out of the
  zone. Loitering counts from that moment. They are tracked and shown all along.
- On 28 VIRAT videos with the middle of the picture as zone, 180 people alert instead of 183. Two of
  those three never moved. The third stood on the zone's edge, was lost, and was found again outside.
- Someone already walking in the zone when tracking starts counts after about their first step or two.
- `Track.travelled` says whether a track has really moved; `report_still` in `tracker/config.py`
  decides whether a kind of object is reported before that (people yes, vehicles no).

## Changes in v14.4

- The replay site shows what the model file says about itself (input size, type, precision, what it
  recognises) and, for new runs, the speed and whether it ran on the graphics card.
- "Model views" outlines what the model was given in each frame: the whole picture, the overlapping
  squares and the close-up. Recordings made before v14.4 do not hold the close-up.

## Changes in v14.5

- The close-up looks at the right things far more often. Scattered movement such as leaves used to
  add up and win from a person; now it counts once per spot, at half weight. With a person or vehicle
  in view, the close-up lands on one in 79 % of the frames instead of 37 % (nine own clips, YOLOv9-s).
- On 28 VIRAT videos, 100 of 195 people are never found instead of 111, all in one scene with small,
  distant people. Own clips barely change. Models of 640x640 get no close-up, so nothing changes there.
- `bench/run.py` can read zone names with spaces.
- v14.5.1: both camera files have a movement mask over the date and time printed on the picture. The
  changing clock counted as movement and drew the close-up to it. A new camera needs its own.

## Changes in v14.6

- Models of 640x640 get a close-up too, on pictures with a short side of about 1410 pixels or more
  (`MIN_DETAIL` 1.1). YOLOX-L then finds more small, distant people. RT-DETR-R101 gets clearly worse
  with it, so better not use that one on such pictures.
- Label files can list `unnamed` people: real, but too small to tell who is who. A track there is no
  mistake, and neither is missing them.
- Replay site: the original pictures at full size, exactly what the model was given; the resolution of
  each clip; "Rerun model"; and `prepare` takes folders and carries on when one video fails.

## Replay site

```
python -m viewer.prepare CLIP [CLIP ...]     # once per clip: runs the detector, makes the video playable
python -m viewer.prepare FOLDER              # the same for every video in a folder (not its subfolders)
python -m viewer                             # then open http://localhost:8765
```

The Model list shows every `.onnx` file in `models/`, by its file name; add a file, refresh the page
and it is there. Changing the model keeps you at the same moment. If a model has not been run on a
clip, the site offers to run it on this computer, one run at a time. `prepare CLIP --model NAME`
does the same from the command line. "Rerun model" runs it again on the open clip; the old result
stays until the new one is complete (`prepare CLIP --again`). Recordings made elsewhere go in `viewer/data/NAME/CLIP.pkl`.

The site plays the original pictures at full size, exactly what the model was given. Camera files are
often HEVC (H.265), which needs Edge or Chrome with the graphics card switched on. A video that cannot
be repacked untouched gets a full-size copy, marked "recompressed" in the clip list.

It runs the current tracker each time a clip opens, so "Rerun tracker" shows the effect of a
code change at once. After changing `adapters/`, use `prepare --redo`. Mistakes are only known
for clips with a file in `bench/labels/`. It listens on this computer only, and git ignores
`viewer/data/`, which holds camera footage. Playback leaves out moments the camera dropped, so
it can run slightly fast; the clock shows the recording's own time.
