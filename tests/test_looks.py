import numpy as np

from adapters.appearance import describe
from adapters.detections import PERSON, Detections, drop_spots
from tracker import SceneMode, SceneState, Tracker
from tracker.look import look_distance

RED, BLUE = (40, 40, 200), (200, 60, 40)


def scene(people, size=(640, 360), light=1.0):
    """people: (x, y_bottom, colour). Returns the picture and perfect boxes."""
    w, h = size
    img = np.full((h, w, 3), int(110 * light), np.uint8)
    boxes = []
    for x, bottom, colour in sorted(people, key=lambda p: p[1]):
        img[bottom - 90:bottom, x - 15:x + 15] = (np.array(colour) * light).clip(0, 255)
        boxes.append([x - 15, bottom - 90, x + 15, bottom])
    n = len(boxes)
    det = Detections(np.array(boxes, float).reshape(-1, 4), np.full(n, .9), np.zeros(n, int),
                     np.full(n, PERSON), size)
    return img, det


def test_same_clothes_match_in_different_light():
    a = describe(*scene([(200, 200, RED), (400, 200, BLUE)]))
    b = describe(*scene([(200, 200, RED), (400, 200, BLUE)], light=0.6))
    d = np.stack([look_distance(x, b) for x in a])
    assert max(d[0, 0], d[1, 1]) + 0.2 < min(d[0, 1], d[1, 0])


def test_half_hidden_person_is_described_by_own_clothes():
    alone = describe(*scene([(200, 200, RED)]))
    img, det = scene([(200, 200, RED), (215, 210, BLUE)])        # blue stands in front
    assert look_distance(alone[0], describe(img, det)[:1])[0] < 0.2
    img, det = scene([(200, 200, RED), (203, 210, BLUE)])
    assert np.isnan(describe(img, det)[0]).all()                   # too little left to see


def test_a_visible_jacket_is_enough_and_missing_halves_are_ignored():
    alone = describe(*scene([(200, 200, RED), (400, 200, BLUE)]))
    jacket = describe(*scene([(200, 200, RED)]))
    jacket[:, jacket.shape[1] // 2:] = np.nan                      # legs hidden
    d = look_distance(jacket[0], alone)
    assert d[0] < 0.1 and d[1] > 0.6
    assert np.isnan(look_distance(np.full_like(alone[0], np.nan), alone)).all()


def run(mode):
    """Two people meet, one hides 1.6 s behind the other, and both walk back."""
    trk, seen = Tracker(), {}
    for f in range(60):
        gap = 100 - 10 * f if f < 10 else 0 if f < 18 else 10 * (f - 18)
        gap = min(gap, 100)
        img, det = scene([(300 - gap, 200, RED), (304 + gap, 204, BLUE)])
        det.looks = describe(img, det)
        if gap == 0:
            det = det.take([1])
        for t in trk.update(det, f / 5, SceneState(mode)):
            if t.observed and gap >= 60:
                seen.setdefault("red" if t.box[0] < 280 else "blue", set()).add(t.id)
    return seen


def test_people_who_meet_and_part_keep_their_ids():
    seen = run(SceneMode.COLOUR)
    assert len(seen["red"]) == len(seen["blue"]) == 1 and seen["red"] != seen["blue"]


def test_ignored_spot_drops_only_the_object_on_it():
    _, det = scene([(100, 200, RED), (110, 230, BLUE), (400, 200, RED)])
    spot = [85 / 640, 110 / 360, 115 / 640, 200 / 360]
    left = drop_spots(det, [spot])
    assert sorted(left.xyxy[:, 0]) == [95, 385]


def test_short_duplicate_on_a_known_person_gets_no_id():
    trk, ids = Tracker(), set()
    for f in range(40):
        _, det = scene([(300, 200, RED)] + ([(306, 206, RED)] if f in (20, 22, 24, 26) else []))
        ids |= {t.id for t in trk.update(det, f / 5)}
    assert ids == {1}


def ids_after_gap(colour, shift):
    """Someone in red stands still, is missed for 0.6 s, and a person is then seen there."""
    trk, ids = Tracker(), set()
    for f in range(30):
        img, det = scene([(300, 200, RED) if f < 15 else (300 + shift, 200, colour)])
        det.looks = describe(img, det)
        ids |= {t.id for t in trk.update(det.take([]) if 12 <= f < 15 else det, f / 5)}
    return len(ids)


def test_somewhat_other_colours_on_the_same_spot_are_the_same_person():
    faded = (72, 44, 168)                          # just past look_veto_lost, as glare can do
    assert ids_after_gap(faded, 6) == 1
    assert ids_after_gap(faded, 60) == 2           # the same colours further away: refused
    assert ids_after_gap(RED, 60) == 1
    assert ids_after_gap(BLUE, 6) == 2             # an entirely different outfit: refused
