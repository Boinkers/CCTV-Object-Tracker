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
| `adapters/onnx_yolo.py` | Runs exported `.onnx` models |
| `adapters/closeup.py` | Picks one small area per frame to look at again |
| `adapters/appearance.py` | Clothing colours, to keep people apart |
| `adapters/background.py` | Did this spot look the same before? Tells leaves from people |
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
- Below 2 FPS a track may not be confirmed.

All thresholds are starting points tuned on simulated scenes, not real footage.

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

- Background that looks like a person, such as leaves against a wall, no longer becomes a
  track. `adapters/background.py` keeps a small picture every 2 s for a minute. A new person
  is refused while the spot looks exactly as it did when nobody was tracked there. They are
  accepted as soon as the picture there changes.
- For this, set `det.past = background.compare(frame, det, t)` before `Tracker.update()`, as
  `show_clip.py` does. Without it the tracker works as before. Fixed cameras only: on a moving
  camera no spot stays the same, so the rule never applies.

## Replay site

```
python -m viewer.prepare CLIP [CLIP ...]     # once per clip: runs the detector, converts the video
python -m viewer                             # then open http://localhost:8765
```

It runs the current tracker each time a clip opens, so "Rerun tracker" shows the effect of a
code change at once. After changing `adapters/`, use `prepare --redo`. Mistakes are only known
for clips with a file in `bench/labels/`. It listens on this computer only, and git ignores
`viewer/data/`, which holds camera footage. Playback leaves out moments the camera dropped, so
it can run slightly fast; the clock shows the recording's own time.
