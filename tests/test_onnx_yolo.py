import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from adapters.onnx_yolo import OnnxYolo, squares


def fake(outputs):
    """An OnnxYolo with a stand-in model that returns the given arrays in turn."""
    d = OnnxYolo.__new__(OnnxYolo)
    d.names, d.wanted = {0: "person", 1: "dog", 2: "car"}, np.array([0, 2])
    d.input, d.dtype, d.size, d.centred = "images", np.float32, [320, 320], False
    d.conf, d.nms_iou, d.corners = 0.08, 0.6, None
    todo = iter(outputs)
    d.session = type("S", (), {"run": lambda self, *a: [next(todo)[None]]})()
    return d


def raw(boxes, scores, centre):
    b = np.array(boxes, float)
    if centre:
        b = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], axis=1)
    return np.concatenate([b, scores], axis=1).T.astype(np.float32)


@pytest.mark.parametrize("centre", [True, False])
def test_both_box_layouts_give_the_same_boxes(centre):
    boxes = [[200, 40, 240, 60], [201, 40, 241, 60], [100, 20, 110, 50], [5, 5, 9, 9]]
    scores = [[0, 0, .9], [0, 0, .6], [.7, 0, 0], [0, .9, 0]]     # duplicate car, person, dog
    d = fake([raw(boxes, scores, centre)])
    out = d(np.zeros((1280, 1280, 3), np.uint8))                   # scale 1/4, no squares
    assert d.corners is not centre and out.frame_size == (1280, 1280)
    got = {int(c): b.round().tolist() for c, b in zip(out.class_ids, out.xyxy)}
    assert got == {2: [800, 160, 960, 240], 0: [400, 80, 440, 200]}


def test_squares_follow_from_the_shape_alone():
    count = {s: len(squares(*s)) for s in
             ((1280, 358), (5120, 1440), (2688, 1520), (1920, 1080), (640, 480), (900, 900), (1080, 1920))}
    assert list(count.values()) == [4, 4, 2, 2, 2, 0, 2]
    for (w, h) in count:
        tiles = squares(w, h)
        assert not tiles or (tiles[0][:2] == (0, 0) and tiles[-1][2:] == (w, h))


def test_vehicle_cut_by_a_square_is_reported_once():
    # picture 640x360, squares at 0..360 and 280..640; the car spans x 250..400
    k, s = 0.5, 320 / 360
    whole = raw([[250 * k, 100 * k, 400 * k, 180 * k]], [[0, 0, .5]], True)
    left = raw([[250 * s, 100 * s, 360 * s, 180 * s]], [[0, 0, .9]], True)
    right = raw([[0, 100 * s, 120 * s, 180 * s]], [[0, 0, .8]], True)
    out = fake([whole, left, right])(np.zeros((360, 640, 3), np.uint8))
    assert len(out) == 1 and out.xyxy[0].round().tolist() == [250, 100, 400, 180]


def test_closeup_adds_small_people_but_not_pieces_of_a_car():
    # picture 1280x1280 (no squares); close-up of 640 at (640, 0), so scale 1/2
    car = raw([[180, 20, 300, 80]], [[0, 0, .8]], True)            # 720..1200 x 80..320
    wheel, person, big = [100, 60, 160, 150], [250, 200, 265, 240], [20, 10, 200, 310]
    close = raw([wheel, person, big], [[0, 0, .9], [.7, 0, 0], [.9, 0, 0]], True)
    out = fake([car, close])(np.zeros((1280, 1280, 3), np.uint8), closeup=(640, 0, 640))
    assert sorted(out.xyxy.round().tolist()) == [[720, 80, 1200, 320], [1140, 400, 1170, 480]]


def test_closeup_of_someone_behind_keeps_the_person_in_front():
    # the head behind overlaps the person in front, who is far too big for a close-up
    front = raw([[200, 40, 240, 150]], [[.8, 0, 0]], True)         # 800..960 x 160..600
    behind = raw([[140, 60, 180, 130]], [[.4, 0, 0]], True)        # 920..1000 x 120..260
    out = fake([front, behind])(np.zeros((1280, 1280, 3), np.uint8), closeup=(640, 0, 640))
    assert sorted(out.xyxy.round().tolist()) == [[800, 160, 960, 600], [920, 120, 1000, 260]]


def test_yolox_gets_bgr_0_255_and_multiplies_object_and_class_scores():
    d, seen = fake([]), []
    d.family = "yolox"
    out = np.array([[160, 80, 40, 20, .5, .8, 0, 0], [10, 10, 4, 4, .1, 0, 0, .1]], np.float32)
    d.session = type("S", (), {"run": lambda s, _, feed: seen.append(feed["images"]) or [out[None]]})()
    frame = np.zeros((320, 320, 3), np.uint8)
    frame[..., 0] = 200                                            # blue
    det = d(frame)
    assert seen[0][0, :, 5, 5].tolist() == [200, 0, 0]
    assert det.xyxy.tolist() == [[140, 70, 180, 90]] and det.scores.round(3).tolist() == [.4]


def test_rtdetr_sees_a_stretched_picture():
    d, seen = fake([]), []
    d.family = "rtdetr"
    logits, boxes = np.array([[2., -9, -9]], np.float32), np.array([[.5, .5, .25, .5]], np.float32)
    d.session = type("S", (), {"run": lambda s, _, feed: seen.append(feed["images"]) or [logits[None], boxes[None]]})()
    b, score, cls, _ = d._detect(np.full((360, 640, 3), 255, np.uint8), (0, 0, 640, 360))
    assert (seen[0] == 1).all()                                    # no padding
    assert b.tolist() == [[240, 90, 400, 270]] and cls.tolist() == [0] and abs(score[0] - .881) < .001
