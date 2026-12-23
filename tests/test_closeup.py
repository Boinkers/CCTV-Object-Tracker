import numpy as np

from adapters.closeup import CloseUp


def picture(x=None, y=None, size=(1520, 2688)):
    rng = np.random.default_rng(0)
    img = np.repeat(rng.integers(60, 70, (*size, 1), dtype=np.uint8), 3, axis=2)
    if x is not None:
        img[y:y + 90, x:x + 35] = 160
    return img


def test_looks_where_something_small_moves_anywhere_in_the_picture():
    for x0, y0 in ((200, 200), (2300, 300), (1200, 1200)):
        c = CloseUp(320)
        c.choose(picture(), None, [], 0.0)
        for k in range(1, 4):
            area = c.choose(picture(x0 + 20 * k, y0), None, [], k / 5)
        ax, ay, side = area
        assert ax <= x0 + 60 <= ax + side and ay <= y0 + 45 <= ay + side


def test_still_picture_and_lights_switching_cause_no_look():
    c = CloseUp(320)
    assert all(c.choose(picture(), None, [], k / 5) is None for k in range(5))
    assert c.choose(picture() + 80, None, [], 1.2) is None


def test_low_resolution_picture_is_skipped():
    c = CloseUp(320)
    for k in range(4):
        assert c.choose(picture(300 + 20 * k, 100, (358, 1280)), None, [], k / 5) is None


def test_movement_mask_hides_movement_only_inside_it():
    left = np.array([[0, 0], [.5, 0], [.5, 1], [0, 1]])
    for x0, looks in ((300, False), (2000, True)):
        c = CloseUp(320, [left])
        areas = [c.choose(picture(x0 + 20 * k, 600), None, [], k / 5) for k in range(4)]
        assert (areas[-1] is not None) == looks
