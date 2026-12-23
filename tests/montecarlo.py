"""python -m tests.montecarlo [seeds]  -- each scene over many random seeds."""
import sys
from .scenarios import HARD, SCENES
from .simulate import run

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print(f"{'scene':32}{'ID switches':>12}{'missed objs':>12}{'false tracks':>13}{'coverage':>10}")
    for name, s in {**SCENES, **HARD}.items():
        rs = [run(**s, seed=5000 + k) for k in range(n)]
        total = n * len(s["objs"])
        missed = sum(len(s["objs"]) - len(r.ids) for r in rs)
        cov = sum(sum(r.seen.values()) for r in rs) / sum(sum(r.visible.values()) for r in rs)
        print(f"{name:32}{sum(r.switches for r in rs):7}/{total:<4}{missed:7}/{total:<4}"
              f"{sum(len(r.false_ids) for r in rs):9}{cov:13.0%}")
