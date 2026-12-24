"""Background that looks like a person, and people who stand still."""
import numpy as np

from adapters.background import Background
from adapters.detections import Detections
from tracker import Tracker

W, H = 640, 360
BOX = np.array([[300, 100, 340, 200]], float)


def scene(person=False, light=1.0, shift=0):
    """A patterned wall, with or without somebody in front of it."""
    rng = np.random.default_rng(1)
    img = np.repeat(np.repeat(rng.integers(40, 200, (H // 8, W // 8, 1), dtype=np.uint8), 8, 0), 8, 1)
    img = np.repeat(img, 3, axis=2)
    if person:
        rng = np.random.default_rng(2)
        img[100:200, 305 + shift:335 + shift] = np.repeat(rng.integers(20, 230, (20, 30, 3), dtype=np.uint8), 5, 0)
    noise = np.random.default_rng(int(light * 1000) + shift).normal(0, 3, img.shape)
    return np.clip(img * light + noise, 0, 255).astype(np.uint8)


def watch(frames):
    """frames: (picture, detected?) at 5 per second. Returns the seconds at which someone is tracked."""
    trk, background, seen = Tracker(), Background(), []
    for f, (img, detected) in enumerate(frames):
        b = BOX if detected else BOX[:0]
        n = len(b)
        det = Detections(b.copy(), np.full(n, .8), np.zeros(n, int), np.zeros(n, int), (W, H))
        det.past = background.compare(img, det, f / 5)
        if any(t.observed for t in trk.update(det, f / 5)):
            seen.append(round(f / 5, 1))
    return seen


def test_a_pattern_that_was_always_there_is_not_a_person():
    wall = [scene(light=1 + .02 * (f % 3)) for f in range(150)]
    assert watch([(p, f >= 75) for f, p in enumerate(wall)]) == []


def test_someone_who_arrives_and_stands_still_is_tracked_at_once():
    frames = [(scene(), False)] * 75 + [(scene(person=True), True)] * 150
    seen = watch(frames)
    assert seen[0] <= 15.6 and seen[-1] == 44.8


def test_someone_standing_still_is_found_again_when_the_detector_lost_them():
    here = scene(person=True)
    frames = [(scene(), False)] * 50 + [(here, True)] * 100 + [(here, False)] * 75 + [(here, True)] * 25
    seen = watch(frames)
    assert any(45 < t <= 45.8 for t in seen)


def test_someone_overlooked_until_now_is_tracked_as_soon_as_they_move():
    frames = [(scene(person=True), f >= 75) for f in range(100)] + [(scene(person=True, shift=9), True)] * 10
    seen = watch(frames)
    assert 20 <= seen[0] <= 20.8
