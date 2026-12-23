"""People close together: hiding behind each other, and boxes that belong to a neighbour."""
import numpy as np

from adapters.detections import Detections
from tracker import Tracker


def track(frames, fps=5):
    """frames: per frame a list of (x centre, bottom, height, score). Returns, per frame,
    {rounded x: ID} of everyone in view."""
    trk, out = Tracker(), []
    for f, people in enumerate(frames):
        b = np.array([[x - .2 * h, y - h, x + .2 * h, y] for x, y, h, _ in people], float).reshape(-1, 4)
        n = len(b)
        det = Detections(b, np.array([p[3] for p in people], float), np.zeros(n, int), np.zeros(n, int), (1920, 1080))
        out.append({round(float(t.box[[0, 2]].mean())): t.id for t in trk.update(det, f / fps) if t.observed})
    return out


FRIEND = (600, 600, 100, .9)


def walk(a, b, n):
    return [(x, 590, 100, .9) for x in np.linspace(a, b, n)]


def test_coming_out_from_behind_a_friend_after_a_long_time_keeps_the_id():
    hidden = [[FRIEND]] * 60                                               # 12 s
    out = track([[FRIEND, p] for p in walk(900, 610, 20)] + hidden + [[FRIEND, p] for p in walk(630, 900, 20)])
    assert len(set(out[15].values()) | set(out[-1].values())) == 2


def test_someone_arriving_from_elsewhere_is_new_even_if_a_person_is_hidden():
    hidden = [[FRIEND]] * 30
    out = track([[FRIEND, p] for p in walk(900, 610, 20)] + hidden + [[FRIEND, p] for p in walk(100, 540, 30)])
    assert max(out[-1].values()) == 3 and len(out[-1]) == 2


def test_the_box_of_a_passer_by_does_not_take_over_someone_standing():
    # his box fails for a moment, just as somebody taller walks by in front, lower in the picture
    stand, passer = (600, 500, 100, .9), (640, 560, 140, .9)
    out = track([[stand]] * 15 + [[passer]] * 2 + [[stand, passer]] * 10)
    assert out[-1][600] == out[10][600] == 1 and out[-1][640] == 2


def test_a_weak_sliver_beside_someone_does_not_drag_their_track_away():
    trk = Tracker()
    ids = []
    for f in range(40):
        rows = [[580, 400, 620, 500, .9]]
        if 15 <= f < 20:                                                    # hidden; a thin junk box drifts off
            rows = [[566 - 6 * (f - 15), 392, 578 - 6 * (f - 15), 484, .15]]
        a = np.array(rows, float)
        det = Detections(a[:, :4], a[:, 4], np.zeros(1, int), np.zeros(1, int), (1920, 1080))
        ids += [t.id for t in trk.update(det, f / 5) if t.observed and f >= 20]
    assert set(ids) == {1}


def test_a_stranger_who_appears_near_someone_does_not_inherit_an_id():
    # 1 is lost while walking near the friend, never behind them; later a stranger is there
    near = [(x, 590, 100, .9) for x in np.linspace(900, 665, 20)]
    out = track([[FRIEND, p] for p in near] + [[FRIEND]] * 30 + [[FRIEND, (665, 590, 100, .9)]] * 8)
    assert max(out[-1].values()) == 3
