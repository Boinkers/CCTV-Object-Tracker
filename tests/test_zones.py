from datetime import datetime
import numpy as np

from analytics.zones import Zone, ZoneMonitor, ZoneRule
from tracker import Group, Tracker
from .simulate import Obj, line, run

SQUARE = np.array([[400, 400], [800, 400], [800, 700], [400, 700]])
NOON = datetime(2026, 1, 1, 12)


def watch(objs, zone=None, when=NOON, **kw):
    zones, events = ZoneMonitor([zone or Zone("drive", SQUARE)]), []
    run(objs, on_frame=lambda t, out: events.extend(zones.update(out, t, when)), **kw)
    return zones, events


def test_walk_through_counts_once():
    z, ev = watch([Obj(line(200, 500, 85))], seconds=12)
    assert [e.kind for e in ev] == ["enter", "exit"] and z.counts["drive"][Group.PERSON] == 1


def test_walking_past_outside_is_ignored():
    assert watch([Obj(line(200, 200, 85))], seconds=12)[1] == []


def test_loiter_fires_once_at_30_s():
    ev = watch([Obj(line(600, 500, 0), start=2)], seconds=60)[1]
    loiter = [e for e in ev if e.kind == "loiter"]
    assert len(loiter) == 1 and 29.9 <= loiter[0].dwell_s <= 30.5


def test_new_id_in_same_place_is_not_a_new_visitor():
    # hidden 6 s, longer than the tracker remembers: new ID, same visit
    z, ev = watch([Obj(line(600, 500, 0), start=2, hidden=((10, 16),))], seconds=45)
    assert z.counts["drive"][Group.PERSON] == 1
    assert [e.kind for e in ev] == ["enter", "loiter"] and ev[1].track_id != ev[0].track_id


def test_night_only_rule_wraps_midnight():
    night = Zone("drive", SQUARE, rules=(ZoneRule(22, 5),))
    person = [Obj(line(600, 500, 0), start=2)]
    assert watch(person, night)[1] == []
    assert watch(person, night, when=datetime(2026, 1, 1, 2))[1][0].kind == "enter"


def test_second_car_through_an_edge_zone_is_a_new_visit():
    from tracker import Tracker
    from .road import W, H, car, frame_boxes
    from adapters.detections import Detections
    edge = Zone("edge", np.array([[0, 400], [500, 400], [500, 900], [0, 900]]))
    trk, zones, enters = Tracker(), ZoneMonitor([edge]), []
    objs = [car(0, -1, 700, 600), car((W + 320) / 700 + 0.4, 1, 700, 640)]
    for f in range(35):
        b = np.array([r[1] for r in frame_boxes(objs, f / 5)], float).reshape(-1, 4)
        n = len(b)
        out = trk.update(Detections(b, np.full(n, .9), np.full(n, 2), np.ones(n, int), (W, H)), f / 5)
        enters += [e for e in zones.update(out, f / 5, NOON) if e.kind == "enter"]
    assert len(enters) == 2 and zones.counts["edge"][Group.VEHICLE] == 2


def tracks_at(*people):
    """(id, x) -> minimal confirmed tracks standing at y=600 inside SQUARE."""
    from tracker import Track
    out = []
    for i, x in people:
        t = Track(group=Group.PERSON, first_seen=0.0, id=i, score=0.9)
        t.box = np.array([x - 20, 500, x + 20, 600.0])
        out.append(t)
    return out


def play(frames):
    """frames: list of (seconds, people). Returns the IDs that raised "enter"."""
    z, t, got = ZoneMonitor([Zone("drive", SQUARE)]), 0.0, []
    for seconds, people in frames:
        for _ in range(int(seconds * 5)):
            got += [e.track_id for e in z.update(tracks_at(*people), t, NOON) if e.kind == "enter"]
            t += 0.2
    return got


def test_person_reappearing_beside_a_friend_does_not_alert_again():
    # 2 hides behind 1; they walk on together; 2 comes back out as 3, 20 s later
    walk = [(1, [(1, x)]) for x in range(520, 720, 10)]
    assert play([(3, [(1, 500), (2, 530)]), *walk, (3, [(1, 720), (3, 750)])]) == [1, 2]


def test_recognised_after_hiding_anywhere_in_the_zone_does_not_alert_again():
    assert play([(3, [(1, 420)]), (20, []), (3, [(1, 780)])]) == [1]


def test_newcomers_joining_a_group_always_alert():
    # nobody vanished: 3 is new. One vanished: only one of two newcomers is excused
    assert play([(3, [(1, 500), (2, 530)]), (3, [(1, 500), (2, 530), (3, 560)])]) == [1, 2, 3]
    assert play([(3, [(1, 500), (2, 530)]), (5, [(1, 500)]),
                 (3, [(1, 500), (3, 530), (4, 560)])]) == [1, 2, 4]


def test_stepping_out_and_back_is_one_visit():
    assert play([(2, [(1, 500)]), (5, [(1, 380)]), (2, [(1, 500)])]) == [1]


def at_depth(depth, seconds, frame=None, zone=SQUARE):
    """IDs that alert when someone 100 px tall stands `depth` px above the zone's lower edge."""
    z, got = ZoneMonitor([Zone("drive", zone, frame=frame)]), []
    for k in range(int(seconds * 5)):
        people = tracks_at((1, 600))
        people[0].box = np.array([580, 600 - depth, 620, 700.0 - depth])
        got += [(e.track_id, round(k / 5, 1)) for e in z.update(people, k / 5, NOON) if e.kind == "enter"]
    return got


def test_brushing_the_edge_alerts_only_when_someone_stays():
    assert at_depth(4, 1.6) == []                   # feet just over the line, then gone
    assert at_depth(4, 4) == [(1, 2.0)]             # stays there: never missed
    assert at_depth(40, 1.6) == [(1, 0.2)]          # clearly inside: at once


def test_picture_border_is_not_a_zone_edge():
    assert at_depth(1, 1, frame=(1200, 700)) == [(1, 0.2)]
    everything = np.array([[0, 0], [1200, 0], [1200, 700], [0, 700]])
    assert at_depth(0.5, 1, frame=(1200, 700), zone=everything) == [(1, 0.2)]


def test_benchmark_counts_someone_once_across_zones_but_not_repeats():
    from bench.run import count
    a, b, again = ("1.0", "road", "person", "1"), ("2.0", "path", "person", "1"), ("60.0", "road", "person", "1")
    assert count([a, b]) == ({"person": 1, "vehicle": 0}, 1)
    assert count([a, b, again]) == ({"person": 2, "vehicle": 0}, 1)


def test_camera_file_masks_by_foot_point(tmp_path):
    import json
    from adapters.detections import Detections
    from analytics.camera import Camera
    f = tmp_path / "cam.json"
    f.write_text(json.dumps({"zones": {"a": [[0, 0], [1, 0], [1, 1], [0, 1]]}, "masks": [
        {"for": "people", "polygon": [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]}]}))
    boxes = np.array([[45, 40, 55, 50], [45, 40, 55, 50], [45, 40, 55, 90]], float)
    det = Detections(boxes, np.ones(3), np.zeros(3, int), np.array([0, 1, 0]), (100, 100))
    cam = Camera.load(str(f))
    assert cam.drop_masked(det).xyxy[:, 3].tolist() == [50, 90]      # the vehicle and the tall person
    assert cam.zones_for(200, 50)[0].polygon.max(0).tolist() == [200, 50]
    assert cam.movement_masks == []                                  # optional in the file


def test_standing_there_since_the_start_raises_nothing():
    z, ev = watch([Obj(line(600, 500, 0))], seconds=60)
    assert ev == [] and z.counts["drive"][Group.PERSON] == 0
    assert watch([Obj(line(600, 500, 0), hidden=((10, 16),))], seconds=45)[1] == []   # new ID
    ev = watch([Obj(line(600, 500, 0)), Obj(line(200, 560, 85))], seconds=12)[1]      # others count
    assert [e.kind for e in ev] == ["enter", "exit"]


def test_there_since_the_start_counts_once_they_move():
    ev = watch([Obj(line(450, 500, 85))], seconds=8)[1]                  # walking all along
    assert [e.kind for e in ev] == ["enter", "exit"] and ev[0].time < 1.5
    later = lambda t: (500 + 85 * min(max(t - 40, 0), 2), 500, 40, 100)
    z, ev = watch([Obj(later)], seconds=80)
    assert [e.kind for e in ev] == ["enter", "loiter"] and 40.4 < ev[0].time < 41.5
    assert ev[1].time - ev[0].time > 28 and z.counts["drive"][Group.PERSON] == 1
    ev = watch([Obj(lambda t: (430 - 85 * max(t - 10, 0), 500, 40, 100))], seconds=14)[1]
    assert [e.kind for e in ev] == ["enter", "exit"]                     # out within half a height
    ev = watch([Obj(later, hidden=((10, 16),))], seconds=60)[1]          # moves under a new ID
    assert [e.kind for e in ev] == ["enter"]


def test_benchmark_reads_zone_names_with_spaces():
    from bench.run import read_alerts
    text = ("   time  alert\n"
            "   3.2s  enter road zone: vehicle 4\n"
            "   5.0s  exit road zone: vehicle 4\n"
            "  12.4s  enter pavement: person 11\n")
    assert read_alerts(text) == [("3.2", "road zone", "vehicle", "4"), ("12.4", "pavement", "person", "11")]
