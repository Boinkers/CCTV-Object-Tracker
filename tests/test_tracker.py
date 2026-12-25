import time
import numpy as np
import pytest

from adapters.detections import PERSON, VEHICLE, Detections, from_arrays
from tracker import Group, SceneMode, SceneMonitor, SceneState, Tracker, kalman
from .scenarios import SCENES
from .simulate import Obj, line, run

CLUTTER = "IR, 25% misses, clutter"


@pytest.mark.parametrize("name", list(SCENES))
def test_scene_keeps_ids(name):
    s = SCENES[name]
    rs = [run(**s, seed=k) for k in range(10)]
    assert sum(r.switches for r in rs) == 0
    assert all(len(r.ids) == len(s["objs"]) for r in rs)       # nobody missed
    if name != CLUTTER:
        assert not any(r.false_ids for r in rs)


def one(cx, cy, w=40, h=100, score=0.9, group=PERSON):
    return Detections(np.array([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]], float),
                      np.array([score]), np.array([0]), np.array([group]))


def test_kalman_matches_the_full_8x8_filter():
    rng = np.random.default_rng(0)
    z0, r, dt, psd = np.array([[100., 200, 40, 100]]), np.full((1, 4), 9.), 0.17, 0.7
    s = kalman.initiate(z0, r, np.array([1.5]), 0.15)
    x = np.r_[s.pos[0], s.vel[0]]
    P = np.diag(np.r_[s.cov[0, :, 0], s.cov[0, :, 2]])
    H, F = np.eye(4, 8), np.eye(8)
    F[:4, 4:] = np.eye(4) * dt
    for _ in range(20):
        q = psd * x[3] ** 2 * np.array([1, 1, .05, .05])
        Q = np.block([[np.diag(q * dt**3 / 3), np.diag(q * dt**2 / 2)],
                      [np.diag(q * dt**2 / 2), np.diag(q * dt)]])
        x, P = F @ x, F @ P @ F.T + Q
        z = z0[0] + rng.normal(0, 3, 4)
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.diag(r[0]))
        x, P = x + K @ (z - H @ x), (np.eye(8) - K @ H) @ P
        kalman.predict(s, dt, np.array([psd]), 0.05)
        kalman.update(s, z[None], r)
    np.testing.assert_allclose(np.r_[s.pos[0], s.vel[0]], x, rtol=1e-6)
    np.testing.assert_allclose(s.cov[0, :, 0], np.diag(P)[:4], rtol=1e-6)


def test_confirms_within_budget_at_2_fps():
    assert run([Obj(line(200, 500, 60))], seconds=5, fps=2, miss=0).first[0] <= 2.0


def test_weak_boxes_never_create_a_track():
    trk = Tracker()
    assert not any(trk.update(one(100, 100, score=0.3), f / 10) for f in range(50))


def test_lost_track_expires_after_3_s():
    trk = Tracker()
    for f in range(10):
        trk.update(one(100, 100), f / 10)
    out = [len(trk.update(Detections.empty(), 0.9 + f / 10)) for f in range(1, 41)]
    assert out[28] == 1 and out[31] == 0


def test_empty_first_frame_and_clock_jump_backwards():
    trk = Tracker()
    trk.update(Detections.empty(), 5000.0)
    for f in range(10):
        a = trk.update(one(100, 100), 5000.1 + f / 10)
    b = trk.update(one(100, 100), 12.0)
    assert a[0].id == b[0].id and trk.t < 2


def test_person_and_motorcycle_are_separate_tracks():
    trk = Tracker()
    for f in range(10):
        a, b = one(100 + 5 * f, 100), one(100 + 5 * f, 110, group=VEHICLE)
        out = trk.update(Detections(*(np.concatenate([getattr(a, k), getattr(b, k)])
                                      for k in ("xyxy", "scores", "class_ids", "groups"))), f / 10)
    assert {t.group for t in out} == {Group.PERSON, Group.VEHICLE}


def test_camera_motion_hook():
    trk, rng = Tracker(), np.random.default_rng(1)
    x, ids = 500.0, set()
    for f in range(40):
        jump = rng.choice([-150, 150]) if f else 0
        x += jump
        for t in trk.update(one(x, 400), f / 10, warp=np.array([[1, 0, jump], [0, 1, 0.]])):
            ids.add(t.id)
    assert len(ids) == 1


def test_scene_monitor_day_ir_and_onvif():
    rng = np.random.default_rng(0)
    colour = rng.integers(60, 200, (240, 320, 3), dtype=np.uint8)
    grey = np.repeat(colour[..., :1], 3, axis=2)
    m = SceneMonitor()
    assert m.update(colour, 0).mode == SceneMode.COLOUR
    states = [m.update(grey, 0.1 * k) for k in range(1, 60)]
    assert states[0].switching and states[-1] == SceneState(SceneMode.IR, False)
    assert SceneMonitor().update(colour, 0, ir_active=True).mode == SceneMode.IR
    assert SceneMonitor().update(colour // 8, 0).mode == SceneMode.LOW_LIGHT


def test_adapter_matches_by_name_and_drops_duplicates():
    box = [[0, 0, 100, 50], [1, 0, 100, 50], [5, 5, 30, 40], [0, 0, 9, 9], [5, 5, 5, 40]]
    a = from_arrays(box, [.9, .6, .8, .9, .9], [3, 8, 1, 18, 1],
                    {1: "person", 3: "car", 8: "truck", 18: "dog"})
    b = from_arrays(box[2:3], [.8], [0], ["person", "bicycle", "car"])
    assert sorted(a.class_ids) == [1, 3] and b.groups.tolist() == [PERSON]


def test_latency_15_objects_within_5_ms():
    trk, ms = Tracker(), []
    rng = np.random.default_rng(0)
    for f in range(300):
        c = np.column_stack([100 + 110 * np.arange(15) + 2 * f, 300 + 45 * np.arange(15)])
        c = c + rng.normal(0, 3, c.shape)
        d = Detections(np.column_stack([c - [20, 50], c + [20, 50]]), np.full(15, .9),
                       np.zeros(15, int), np.zeros(15, int))
        a = time.perf_counter()
        trk.update(d, f / 10)
        ms.append((time.perf_counter() - a) * 1e3)
    print(f"\nlatency, 15 objects: median {np.median(ms):.2f} ms, p99 {np.percentile(ms, 99):.2f} ms")
    assert np.median(ms) < 5


# --- reported on real footage: IDs reused after a car left, or swapped in passing
@pytest.mark.parametrize("fps", [5, 10])
def test_road_ids_are_not_reused_or_swapped(fps):
    from .road import score
    r = score(20, fps, base=40000)
    assert sum(v[0] for v in r.values()) <= 1        # of 120 runs
    assert sum(v[1] for v in r.values()) <= 2
    assert sum(v[2] for v in r.values()) == 0


def test_car_leaving_then_another_entering_gets_a_new_id():
    from .road import W, car, play
    for gap in (0.2, 0.6, 1.0, 2.0):
        ids, owners = play([car(0, -1, 700, 600), car((W + 320) / 700 + gap, 1, 700, 680)], 7, miss=0)
        assert ids[0] != ids[1] and all(len(o) == 1 for o in owners.values())


@pytest.mark.parametrize("name", ["small", "large_input", "tiles"])
def test_real_clip_front_road(name):
    """Recorded detector boxes. Five vehicles: three leave left, a van goes right,
    an SUV passes it going left. In one set a single box covers van and SUV; in the
    other a car leaves behind a tree just before the van comes out from there."""
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).parent / "data" / f"front_road_{name}.json").read_text())
    trk, xs = Tracker(), {}
    for n, rows in enumerate(d["frames"]):
        a = np.array(rows, float).reshape(-1, 7)
        det = Detections(a[:, :4], a[:, 4], a[:, 5].astype(int), a[:, 6].astype(int),
                         tuple(d["frame_size"]))
        for t in trk.update(det, n / d["fps"]):
            if t.observed and t.group == Group.VEHICLE:
                xs.setdefault(t.id, []).append(t.box[0])
    went = ["left" if x[-1] < x[0] else "right" for x in xs.values()]
    assert went == ["left", "left", "left", "right", "left"]


def test_car_that_really_stops_and_reverses_keeps_its_id():
    def x(t):
        return 200 + 300 * min(t, 3) - 200 * max(0, t - 4.5)
    trk, ids = Tracker(), set()
    rng = np.random.default_rng(0)
    for f in range(40):
        d = one(x(f / 5) + rng.normal(0, 2), 500, 240, 110, group=VEHICLE)
        ids |= {t.id for t in trk.update(d, f / 5)}
    assert ids == {1}


def test_person_whose_legs_vanish_keeps_the_id():
    trk, ids = Tracker(), set()
    for f in range(40):
        x = 300 + 12 * f
        full = one(x, 300, 40, 120)
        upper = one(x, 270, 40, 60)                    # same head, legs lost in glare
        for t in trk.update(upper if 15 <= f < 20 or 28 <= f < 30 else full, f / 5):
            ids.add(t.id)
    assert ids == {1}


def test_person_first_seen_as_half_becomes_whole_under_one_id():
    trk, ids = Tracker(), set()
    for f in range(30):
        x = 300 + 12 * f
        d = one(x, 270, 40, 55) if f < 8 else one(x, 300, 40, 120)
        ids |= {t.id for t in trk.update(d, f / 5)}
    assert ids == {1}


def vehicle_reported(path, seconds=10, fps=5, group=VEHICLE):
    """Times at which the only object in view is reported. path: t -> x1, y1, x2, y2."""
    trk, times = Tracker(), []
    for f in range(int(seconds * fps)):
        det = Detections(np.array([path(f / fps)], float), np.array([0.9]), np.array([0]),
                         np.array([group]), (1920, 1080))
        if trk.update(det, f / fps):
            times.append(f / fps)
    assert any(t.confirmed for t in trk.tracks)            # followed either way
    return times


def test_only_vehicles_must_move_to_be_reported():
    still = lambda t: (800, 450, 1100, 550)
    assert vehicle_reported(still) == []
    assert vehicle_reported(still, group=PERSON)


def test_parked_car_is_reported_when_it_drives_off_and_after_it_stops():
    def path(t):
        x = 100 * np.clip(t - 5, 0, 2)
        return 800 + x, 450, 1100 + x, 550
    times = vehicle_reported(path, seconds=20)
    assert 5 < times[0] <= 6 and times[-1] == 19.8


def test_something_passing_in_front_is_not_movement():
    assert vehicle_reported(lambda t: (800 + 60 * (3 < t < 6), 450, 1100, 550)) == []


def test_id_hopping_to_the_next_parked_car_is_not_movement():
    assert vehicle_reported(lambda t: (800 + 80 * (t > 4), 450, 1100 + 80 * (t > 4), 550)) == []


def test_car_entering_the_picture_is_reported_before_it_is_fully_in():
    def path(t):
        return 0, 450, 30 + 100 * t, 550
    assert vehicle_reported(path, seconds=2.5)[0] <= 1
