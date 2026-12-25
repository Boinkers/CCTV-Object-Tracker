from bench.ids import score


def label(**objects):
    """name=[(t, x, visible)]: a person 0.1 wide at x."""
    times = sorted({t for v in objects.values() for t, _, _ in v})
    return {"times": times, "objects": {n: {"group": "person", "boxes": {
        str(t): [x, .2, x + .1, .6, vis] for t, x, vis in v}} for n, v in objects.items()}}


def shown(rows):
    """{t: [(id, x)]} -> what the tracker shows."""
    return lambda t: [(i, "person", [x, .2, x + .1, .6]) for i, x in rows.get(t, [])]


A, B = [(t, .1, 1) for t in range(4)], [(t, .7, 1) for t in range(4)]


def test_perfect_tracking():
    s = score(label(a=A, b=B), shown({t: [(1, .1), (2, .7)] for t in range(4)}))
    assert (s.missed, s.switches, s.extra_ids, s.shared, s.false_ids, s.idf1) == (0, 0, 0, 0, 0, 1.0)


def test_swap_new_id_miss_and_false_track_are_each_counted():
    swap = score(label(a=A, b=B), shown({t: [(1, .1), (2, .7)] if t < 2 else [(2, .1), (1, .7)]
                                         for t in range(4)}))
    assert (swap.switches, swap.extra_ids, swap.shared, swap.idf1) == (2, 2, 2, 0.5)
    new = score(label(a=A), shown({t: [(1 if t < 2 else 5, .1)] for t in range(4)}))
    assert (new.switches, new.extra_ids, new.shared, new.idf1) == (1, 1, 0, 0.5)
    miss = score(label(a=A), shown({0: [(1, .1)], 1: [(1, .1), (9, .5)]}))
    assert (miss.missed, miss.false_ids, miss.never) == (2, 1, 0)
    assert miss.events == [(1, "false", None, 9, None), (2, "missed", "a", None, None), (3, "missed", "a", None, None)]
    assert new.events == [(2, "switch", "a", 5, 1)]
    assert score(label(a=A), shown({})).never == 1


def test_mostly_hidden_or_coinciding_people_are_not_held_against_the_tracker():
    hidden = score(label(a=[(0, .1, 1), (1, .1, 0)]), shown({0: [(1, .1)]}))
    assert hidden.missed == 0 and hidden.idf1 == 1.0
    together = label(a=[(0, .1, 1), (1, .40, 1), (2, .1, 1)], b=[(0, .7, 1), (1, .41, 1), (2, .7, 1)])
    s = score(together, shown({0: [(1, .1), (2, .7)], 1: [(2, .40), (1, .41)], 2: [(1, .1), (2, .7)]}))
    assert s.switches == 0


def test_a_track_on_someone_too_small_to_name_is_no_mistake():
    label = {"times": [1.0, 2.0], "objects": {"A": {"group": "person", "boxes": {
        "1.0": [.1, .1, .2, .4, 1], "2.0": [.1, .1, .2, .4, 1]}}},
        "unnamed": {"1.0": [[.90, .50, .91, .53]]}}
    named, far, nobody = (1, "person", [.1, .1, .2, .4]), [.90, .50, .91, .53], [.6, .6, .7, .9]
    s = score(label, lambda t: [named, (2, "person", far)])
    assert (s.false_ids, s.missed, s.switches) == (0, 0, 0)
    assert score(label, lambda t: [named, (2, "person", nobody)]).false_ids == 1
    assert score(label, lambda t: [named, (2, "vehicle", far)]).false_ids == 1
    assert score(label, lambda t: [named]).missed == 0               # nor is missing them
