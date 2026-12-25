"""Zone intrusion, loitering and unique counts from confirmed tracks.

An ID can change while the person stays: someone steps behind a friend and comes
back as a new track. That must not alert again. A new track continues an earlier
visit only if somebody really vanished inside the zone without leaving it, and
each vanished person accounts for one newcomer at most. Everyone else alerts.

A box is never exact, so someone walking along the outside of a zone can seem to dip
into it. Only someone clearly inside alerts at once; at the very edge they must stay.

Whoever is in view when tracking starts and has not moved since did not enter anything: no
alert and no count, however long they stay. Once they really move, they count like anyone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from tracker.config import Group


@dataclass(frozen=True)
class ZoneRule:
    """Limits for part of the day. from_hour > to_hour wraps past midnight."""
    from_hour: float = 0.0
    to_hour: float = 24.0
    min_score: float = 0.0
    loiter_s: dict[Group, float] = field(
        default_factory=lambda: {Group.PERSON: 30.0, Group.VEHICLE: 300.0})

    def active(self, hour: float) -> bool:
        if self.from_hour <= self.to_hour:
            return self.from_hour <= hour < self.to_hour
        return hour >= self.from_hour or hour < self.to_hour


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: np.ndarray                       # (K, 2) pixels
    rules: tuple[ZoneRule, ...] = (ZoneRule(),)   # first active rule wins
    groups: frozenset[Group] = frozenset(Group)
    frame: tuple[int, int] | None = None      # picture size, to know its borders

    def contains(self, x: float, y: float) -> bool:
        p = np.asarray(self.polygon, dtype=float)
        q = np.roll(p, -1, axis=0)
        cross = (p[:, 1] > y) != (q[:, 1] > y)
        p, q = p[cross], q[cross]
        at = p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
        return bool((x < at).sum() % 2)

    def depth(self, x: float, y: float) -> float:
        """Pixels to the nearest edge. Edges along the picture's border do not count:
        there the zone goes on out of sight, and people walk in through it."""
        p = np.asarray(self.polygon, dtype=float)
        q = np.roll(p, -1, axis=0)
        if self.frame is not None:
            size = np.array(self.frame, float)
            near = 0.02 * size
            border = (((p <= near) & (q <= near)) | ((p >= size - near) & (q >= size - near))).any(1)
            p, q = p[~border], q[~border]
            if not len(p):
                return np.inf
        d, point = q - p, np.array([x, y])
        along = ((point - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9)
        nearest = p + along.clip(0, 1)[:, None] * d
        return float(np.hypot(*(point - nearest).T).min())


@dataclass(frozen=True)
class ZoneEvent:
    kind: str        # "enter", "loiter" or "exit"
    zone: str
    track_id: int
    group: Group
    time: float
    dwell_s: float


@dataclass
class _Visit:
    since: float
    last_inside: float
    place: tuple[float, float]
    height: float
    group: Group
    track: object = None
    hits: int = 0
    inside: bool = False                    # clearly in the zone, not just brushing its edge
    entered: bool = False
    loitered: bool = False
    companions: frozenset = frozenset()     # who stood next to them when last seen
    exit_sent: bool = False
    still: bool = False                     # there from the start and not moved yet


class ZoneMonitor:
    def __init__(self, zones: list[Zone], enter_hits: int = 2, exit_s: float = 1.0,
                 handover_s: float = 10.0, handover_dist: float = 1.0,
                 hidden_s: float = 60.0, rearm_s: float = 30.0,
                 edge: float = 0.05, edge_s: float = 2.0, start_s: float = 1.0):
        """hidden_s: a person who vanished beside others may reappear beside them this
        long. rearm_s: the same ID stepping out and back in sooner is one visit.
        edge: closer to the zone's edge than this share of their height, someone must
        stay edge_s before they alert. start_s: first seen this soon after the tracker
        started means they were there already."""
        self.start_s = start_s
        self.edge, self.edge_s = edge, edge_s
        self.zones = zones
        self.enter_hits, self.exit_s = enter_hits, exit_s
        self.handover_s, self.handover_dist = handover_s, handover_dist
        self.hidden_s, self.rearm_s = hidden_s, rearm_s
        self._left: dict[tuple[str, int], _Visit] = {}
        self.counts = {z.name: {g: 0 for g in Group} for z in zones}
        self._visits: dict[tuple[str, int], _Visit] = {}
        self._vanished: list[tuple[str, int, _Visit]] = []

    def update(self, tracks, t: float, when: datetime | None = None) -> list[ZoneEvent]:
        """tracks: Tracker.update() output. t: seconds. when: local time for rules."""
        when = when or datetime.now()
        hour = when.hour + when.minute / 60
        live, events = {trk.id for trk in tracks}, []

        for key in [k for k in self._visits if k[1] not in live]:
            visit = self._visits.pop(key)
            if visit.entered and visit.track.exited:
                events.append(self._event("exit", *key, visit, visit.last_inside))
            elif visit.entered or visit.still:    # hidden: may come back under a new ID
                self._vanished.append((*key, visit))
        for item in list(self._vanished):
            gone = t - item[2].last_inside
            if gone > self.handover_s and not item[2].exit_sent:
                item[2].exit_sent = True
                if item[2].entered:
                    events.append(self._event("exit", *item, item[2].last_inside))
            if gone > max(self.handover_s, self.hidden_s):
                self._vanished.remove(item)
        self._left = {k: v for k, v in self._left.items() if t - v.last_inside <= self.rearm_s}

        for zone in self.zones:
            rule = next((r for r in zone.rules if r.active(hour)), None)
            for trk in tracks:
                if trk.group not in zone.groups:
                    continue
                key = (zone.name, trk.id)
                visit = self._visits.get(key)
                if trk.observed and zone.contains(*trk.foot):
                    if visit is None:
                        if rule is None or trk.score < rule.min_score:
                            continue
                        visit = self._visits[key] = self._new_visit(zone.name, trk, t)
                    visit.last_inside, visit.place, visit.track = t, trk.foot, trk
                    visit.height = trk.box[3] - trk.box[1]
                    visit.hits += 1
                    if visit.hits >= self.enter_hits and (
                            t - visit.since >= self.edge_s
                            or zone.depth(*trk.foot) >= self.edge * visit.height):
                        visit.inside = True
                if visit is not None and trk.observed and visit.still and trk.travelled:
                    visit.still, visit.since = False, t       # perhaps a step outside by now
                if visit is not None and visit.inside and not visit.entered and not visit.still:
                    visit.entered = True
                    self.counts[zone.name][trk.group] += 1
                    events.append(self._event("enter", *key, visit, t))
                if visit is None or not trk.observed:
                    continue
                if visit.last_inside == t:
                    limit = rule.loiter_s.get(trk.group) if rule else None
                    if (visit.entered and not visit.loitered and limit is not None
                            and t - visit.since >= limit):
                        visit.loitered = True
                        events.append(self._event("loiter", *key, visit, t))
                elif not visit.still and t - visit.last_inside > self.exit_s:
                    del self._visits[key]
                    if visit.entered:
                        self._left[key] = visit
                        events.append(self._event("exit", *key, visit, visit.last_inside))
        # remember who stands beside whom, for when one of them disappears
        for (z, i), a in self._visits.items():
            if a.last_inside == t:
                a.companions = frozenset(
                    j for (y, j), b in self._visits.items()
                    if y == z and j != i and b.group == a.group and self._near(a, b))
        return events

    def _new_visit(self, zone: str, trk, t: float) -> _Visit:
        """Continue an earlier visit where that is what this is; else start one."""
        h = trk.box[3] - trk.box[1]
        new = _Visit(t, t, trk.foot, h, trk.group)
        new.still = (trk.first_box is not None and trk.first_seen <= self.start_s
                     and not trk.travelled)
        if (zone, trk.id) in self._left:                    # stepped out and back in
            return self._left.pop((zone, trk.id))
        for item in self._vanished:                         # hidden, and recognised again
            if item[:2] == (zone, trk.id):
                self._vanished.remove(item)
                item[2].exit_sent = False
                return item[2]
        best, best_d = None, np.inf
        for item in self._vanished:
            old = item[2]
            if item[0] != zone or old.group != trk.group:
                continue
            d = np.hypot(old.place[0] - trk.foot[0], old.place[1] - trk.foot[1]) / h
            here = d <= self.handover_dist and t - old.last_inside <= self.handover_s
            beside = (trk.group == Group.PERSON and any(
                (zone, i) in self._visits and self._near(self._visits[zone, i], new)
                for i in old.companions))
            if (here or beside) and d < best_d:
                best, best_d = item, d
        if best is not None:
            self._vanished.remove(best)
            best[2].exit_sent = False
            return best[2]
        return new

    @staticmethod
    def _near(a: _Visit, b: _Visit, reach: float = 1.0) -> bool:
        return (np.hypot(a.place[0] - b.place[0], a.place[1] - b.place[1])
                <= reach * max(a.height, b.height))

    @staticmethod
    def _event(kind, zone, track_id, visit, t) -> ZoneEvent:
        return ZoneEvent(kind, zone, track_id, visit.group, t, t - visit.since)
