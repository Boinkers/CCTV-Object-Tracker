"""Named scenes shared by the tests and the Monte Carlo script."""
from adapters.detections import VEHICLE
from tracker import SceneMode, SceneState
from .simulate import Obj, line

ir = SceneState(SceneMode.IR)


def switching(t):
    return SceneState(SceneMode.IR if t >= 5 else SceneMode.COLOUR, 4.8 <= t < 7)


def night4():
    return [Obj(line(200, 500, 85)), Obj(line(1000, 520, -85)),
            Obj(line(300, 540, 95)), Obj(line(900, 480, -70))]


CAR = dict(w=300, h=100)
SCENES = {
    # 85 px/s at 100 px tall is a 1.4 m/s walk; 1100 px/s is a 60 km/h car
    "walkers crossing, 10 fps": dict(objs=[Obj(line(200, 500, 85)), Obj(line(1000, 510, -85))]),
    "walkers crossing, 5 fps": dict(objs=[Obj(line(200, 500, 85)), Obj(line(1000, 510, -85))], fps=5),
    "runner, 5 fps": dict(objs=[Obj(line(100, 500, 200))], seconds=8, fps=5),
    "runner, 3 fps": dict(objs=[Obj(line(100, 500, 200))], seconds=8, fps=3),
    "60 km/h car, 5 fps": dict(objs=[Obj(line(0, 500, 1100, **CAR), VEHICLE)], seconds=3, fps=5),
    "two cars passing, 5 fps": dict(objs=[Obj(line(0, 500, 700, **CAR), VEHICLE),
                                          Obj(line(2500, 560, -700, **CAR), VEHICLE)], seconds=3.5, fps=5),
    "2.5 s behind a wall": dict(objs=[Obj(line(200, 500, 85), hidden=((4, 6.5),))]),
    "stops behind a tree": dict(objs=[Obj(lambda t: (200 + 85 * min(t, 4), 500, 40, 100), hidden=((4, 6.5),))]),
    "hidden while another passes": dict(objs=[Obj(line(200, 500, 85), hidden=((4, 6),)),
                                              Obj(line(1100, 520, -100))]),
    "score drops for 3 s": dict(objs=[Obj(line(200, 500, 85), weak=((3, 6),))]),
    "IR, 25% misses, clutter": dict(objs=[Obj(line(200, 500, 85))], scene=lambda t: ir, miss=0.25,
                                    noise=0.06, clutter=0.3),
    "IR switch, 2 s blackout": dict(objs=[Obj(line(200, 500, 85)), Obj(line(1000, 650, -60))],
                                    scene=switching, blackout=((5, 7),)),
    "parked car hidden 20 s": dict(objs=[Obj(lambda t: (200 + 600 * min(t, 1), 500, 300, 100), VEHICLE, hidden=((10, 30),)),
                                         Obj(line(-9000, 560, 600, **CAR), VEHICLE)], seconds=40),
    "15 people": dict(objs=[Obj(line(100 + 110 * i, 300 + 45 * i, 60 * (-1) ** i)) for i in range(15)]),
}
# Known to be imperfect, so reported by montecarlo.py but not asserted at zero.
HARD = {"IR, 4 cross, 5 fps, 25% misses": dict(objs=night4(), fps=5, miss=0.25, noise=0.06,
                                               scene=lambda t: ir)}
