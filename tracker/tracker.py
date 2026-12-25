"""Day/night multi-object tracker. One instance per camera (or per lens)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from adapters.detections import Detections
from . import kalman
from .config import Group, SceneMode, TrackerConfig
from .kalman import KalmanState
from .matching import BLOCKED, assign, cxcywh_to_xyxy, iou, xyxy_to_cxcywh
from .look import blend, look_distance
from .scene import SceneState
from .track import Motion, Track

# Optional appearance hook: (tracks, detections) -> (N, M) cost to add.
ExtraCost = Callable[[list[Track], Detections], np.ndarray]


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None, extra_cost: ExtraCost | None = None):
        self.cfg = cfg or TrackerConfig()
        self.extra_cost = extra_cost
        self.tracks: list[Track] = []
        self.kf = KalmanState.empty()
        self._next_id = 1
        self._stamp: float | None = None   # last timestamp received
        self._dt = 0.1                     # last good frame interval
        self._frame: np.ndarray | None = None   # picture size, if known
        self._gone: list[Track] = []       # people who vanished without leaving
        self.t = 0.0                       # internal clock, never runs backwards

    # ------------------------------------------------------------------ public
    def update(self, det: Detections, timestamp: float, scene: SceneState = SceneState(),
               warp: np.ndarray | None = None) -> list[Track]:
        """Advance one frame. Call it on empty frames too.

        timestamp: seconds, from the stream rather than arrival time if possible.
        warp: optional 2x3 affine, previous -> current frame, for moving cameras.
        Returns confirmed tracks, including those coasting (`observed` is False). Vehicles
        that have not moved yet are followed too, but only in `self.tracks`.
        """
        self._tick(timestamp)
        if warp is not None:
            self._apply_warp(np.asarray(warp, dtype=float))
        self._predict(scene)
        if det.frame_size is not None:
            self._frame = np.array(det.frame_size, dtype=float)
            self._drop_exited(det.frame_size)

        mode = self.cfg.modes[scene.mode]
        z = xyxy_to_cxcywh(det.xyxy)
        hidden = self._hidden_share(z)
        r = (self._noise(z, det.scores, mode, scene.switching)
             + (self.cfg.blocked_noise * hidden * z[:, [2, 3, 2, 3]]) ** 2)
        self._looks = det.looks if scene.mode != SceneMode.IR else None
        free = det.scores >= mode.low
        strong = det.scores >= mode.high
        self._weak = ~strong
        unmatched = np.ones(len(self.tracks), dtype=bool)
        confirmed = np.array([t.confirmed for t in self.tracks], dtype=bool)
        lost = np.array([t.lost_for for t in self.tracks])

        def stage(track_mask, det_mask, cost_fn, limit):
            ti, di = np.flatnonzero(track_mask & unmatched), np.flatnonzero(det_mask & free)
            if len(ti) and len(di):
                a, b = assign(cost_fn(ti, di, det, z, r, limit), self.cfg.leave_free)
                for i, d in zip(ti[a], di[b]):
                    self._observe(i, det, z, r, d, bool(strong[d]))
                unmatched[ti[a]] = False
                free[di[b]] = False

        c = self.cfg
        # `lost` already includes this frame's interval, so subtract it.
        recent = lost - self._dt <= c.low_max_lost_s
        stage(confirmed, strong, self._motion_cost, c.max_cost_high)
        stage(confirmed & recent, ~strong, self._motion_cost, c.max_cost_low)
        stage(confirmed, strong, self._last_seen_cost, 1 - c.last_seen_min_iou)
        self._match_parts(det, z, r, unmatched, free, strong)
        stage(~confirmed, strong, self._motion_cost, c.max_cost_high)
        stage(~confirmed, ~strong, self._motion_cost, c.max_cost_low)

        for i in np.flatnonzero(unmatched):
            if not self.tracks[i].missed_steps:
                self.tracks[i].beside = self._neighbours(i)
            self.tracks[i].missed_steps += 1
            self.kf.vel[i, 2:] = 0.0       # do not let a hidden box grow or shrink
        self._split_reversed()
        self._remove_dead()
        self._start_tracks(det, z, r, np.flatnonzero(free & strong))

        boxes = cxcywh_to_xyxy(self.kf.pos)
        for trk, box in zip(self.tracks, boxes):
            trk.box = box
        return [t for t in self.tracks
                if t.confirmed and (t.travelled or self.cfg.groups[t.group].report_still)]

    # -------------------------------------------------------------------- time
    def _tick(self, stamp: float) -> None:
        if self._stamp is not None:
            dt = stamp - self._stamp
            if dt > 0:                     # otherwise the camera clock jumped back
                self._dt = dt
            self.t += self._dt
        self._stamp = stamp

    def _predict(self, scene: SceneState) -> None:
        if not self.tracks:
            return
        c, dt = self.cfg, self._dt
        psd = np.zeros(len(self.tracks))
        for i, trk in enumerate(self.tracks):
            hidden = trk.missed_steps > 0
            if hidden and trk.parked:
                self.kf.vel[i] = 0.0       # a hidden parked car stays where it is
                self.kf.cov[i, :, 1:] = 0.0
            else:
                psd[i] = c.groups[trk.group].accel_psd * (c.switch_noise if scene.switching else 1.0)
            if scene.switching and trk.paused_for < c.max_paused_s:
                trk.paused_for += dt
                trk.lost_for += 1e-6       # unseen, but its clock is paused
            else:
                trk.lost_for += dt
        kalman.predict(self.kf, dt, psd, c.size_psd_ratio)

    def _noise(self, z, scores, mode, switching) -> np.ndarray:
        c = self.cfg
        base = (c.meas_std * z[:, 3:4]) ** 2 * (1 + c.score_noise * (1 - scores[:, None]))
        k = np.array([mode.k_pos, mode.k_pos, mode.k_size, mode.k_size])
        return base * k * (c.switch_noise if switching else 1.0)

    def _hidden_share(self, z) -> np.ndarray:
        """(N, 1) How much of each box has a nearer object in front of it, 0 to 1.

        The detector then boxes only the visible part, so the centre and size jump.
        Trusting that would teach the filter a false speed. Nearer = lower in frame.
        """
        c = self.cfg
        if len(z) < 2:
            return np.zeros((len(z), 1))
        grow = 1 + 2 * c.blocked_reach
        inter = np.ones((len(z), len(z)))
        for a in (0, 1):
            reach = (z[:, None, a + 2] + z[None, :, a + 2]) / 2 * grow
            gap = np.abs(z[:, None, a] - z[None, :, a])
            smaller = np.minimum(z[:, None, a + 2], z[None, :, a + 2]) * grow
            inter *= np.clip(np.minimum(reach - gap, smaller), 0, None)
        share = inter / (z[:, 2] * z[:, 3] * grow ** 2)[:, None]
        bottom = z[:, 1] + z[:, 3] / 2
        share[bottom[:, None] >= bottom[None]] = 0.0      # the other one is not in front
        return np.minimum(1.0, 2 * share.max(1))[:, None]

    # ------------------------------------------------------------- association
    def _blocked(self, ti, di, det, a, b) -> np.ndarray:
        """Different group, or an implausible change of size or place."""
        params = [self.cfg.groups[self.tracks[i].group] for i in ti]
        groups = np.array([self.tracks[i].group for i in ti])
        ratio = np.maximum(a[:, None, 3] / b[None, :, 3], b[None, :, 3] / a[:, None, 3])
        slim = np.maximum(a[:, None, 2] / b[None, :, 2], b[None, :, 2] / a[:, None, 2])
        bad = ((groups[:, None] != det.groups[di][None])
               | (ratio > np.array([p.max_size_ratio for p in params])[:, None])
               | ((slim > self.cfg.max_width_ratio) & self._weak[di][None]))
        bad |= self._out_of_place(ti, a, b)
        for k, (i, p) in enumerate(zip(ti, params)):
            trk = self.tracks[i]
            if not trk.missed_steps:
                continue
            step = b[:, :2] - trk.last_obs[:2]
            if p.max_speed is not None:
                reach = (0.5 + p.max_speed * (self.t - trk.last_time)) * trk.last_obs[3]
                bad[k] |= np.linalg.norm(step, axis=1) > reach
        return bad

    def _out_of_place(self, ti, a, b) -> np.ndarray:
        """Whatever hides part of a person, their head or their feet stay where expected.
        A box where neither does is somebody else."""
        c = self.cfg
        side = a[:, None, 0] - b[None, :, 0]
        head = np.hypot(side, (a[:, None, 1] - a[:, None, 3] / 2) - (b[None, :, 1] - b[None, :, 3] / 2))
        feet = np.hypot(side, (a[:, None, 1] + a[:, None, 3] / 2) - (b[None, :, 1] + b[None, :, 3] / 2))
        off = np.minimum(head, feet) / a[:, None, 3]
        tracks = [self.tracks[i] for i in ti]
        limit = np.array([c.place_max + c.place_grow * (self.t - t.last_time - self._dt)
                          if t.confirmed and t.group == Group.PERSON else np.inf for t in tracks])
        return off > limit[:, None]

    def _motion_cost(self, ti, di, det, z, r, limit) -> np.ndarray:
        c, p, b = self.cfg, self.kf.pos[ti], z[di]
        var = self.kf.cov[ti][:, None, :2, 0] + r[di][None, :, :2]
        delta = b[None, :, :2] - p[:, None, :2]
        d2 = (delta ** 2 / var).sum(-1)

        # How far may this track have moved this frame, in box heights?
        spread = np.sqrt(self.kf.cov[ti][:, :2, 0].max(1)) / p[:, 3]
        step = np.linalg.norm(self.kf.vel[ti][:, :2], axis=1) * self._dt / p[:, 3]
        w_iou = (c.w_iou / (1 + np.maximum(spread, 0.5 * step)))[:, None]
        w_mot = c.w_iou + c.w_motion - w_iou      # IoU gives way to motion
        overlap = iou(p, b, expand=np.clip(0.5 * spread, 0.05, 0.5))

        tracks = [self.tracks[i] for i in ti]
        stale = np.array([np.clip((t.lost_for - self._dt) / c.groups[t.group].lost_s, 0, 1)
                          for t in tracks])
        turn = self._direction_error(tracks, b)
        cost = (w_iou * (1 - overlap) + w_mot * d2 / c.gate
                + c.w_direction * turn)
        if self.extra_cost is not None:
            cost = cost + self.extra_cost(tracks, det.take(di))
        bad = ((d2 > c.gate) | (cost > limit) | self._flipped(tracks, turn, b)
               | self._blocked(ti, di, det, p, b))
        # A hidden track's covariance grows until everything looks close to it.
        # The penalty makes it lose to a visible rival, but never blocks a match.
        return np.where(bad, BLOCKED, cost + c.w_stale * stale[:, None] + self._look_cost(tracks, di, b))

    def _direction_error(self, tracks: list[Track], b: np.ndarray) -> np.ndarray:
        """OC-SORT momentum from real observations: 0 same heading, 1 opposite."""
        c = self.cfg
        start, end = np.empty((len(tracks), 2)), np.empty((len(tracks), 2))
        for k, trk in enumerate(tracks):
            end[k] = trk.last_obs[:2]
            start[k] = end[k]
            for t, box in reversed(trk.history):
                start[k] = box[:2]
                if trk.last_time - t >= c.direction_span_s:
                    break
        h = np.array([t.last_obs[3] for t in tracks])
        u, v = end - start, b[None, :, :2] - end[:, None]
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=2)
        cos = (u[:, None] * v).sum(-1) / np.maximum(nu[:, None] * nv, 1e-9)
        err = np.arccos(np.clip(cos, -1, 1)) / np.pi
        moved = np.minimum(nu[:, None], nv) > c.direction_min_move * h[:, None]
        return np.where(moved, err, 0.0)

    def _last_seen_cost(self, ti, di, det, z, r, limit) -> np.ndarray:
        """For objects that stopped while hidden: compare with where they were."""
        a = np.array([self.tracks[i].last_obs for i in ti])
        cost = 1 - iou(a, z[di], expand=0.1)
        tracks = [self.tracks[i] for i in ti]
        bad = ((cost > limit) | self._flipped(tracks, self._direction_error(tracks, z[di]), z[di])
               | self._blocked(ti, di, det, a, z[di]))
        return np.where(bad, BLOCKED, cost + self._look_cost(tracks, di, z[di]))

    def _look_cost(self, tracks: list[Track], di, b: np.ndarray) -> np.ndarray:
        """Different clothes make a match less attractive. Clearly different clothes
        rule it out for anyone not seen in the previous frame, unless the box is right
        where they were: light and glare change colours, and strangers come from elsewhere.
        There the difference still counts as a cost, so a wholly different outfit loses."""
        c, out = self.cfg, np.zeros((len(tracks), len(di)))
        if self._looks is None:
            return out
        seen = self._looks[di]
        for k, trk in enumerate(tracks):
            if trk.look is not None:
                gap = (look_distance(trk.look, seen) - c.look_same) / c.look_range
                out[k] = c.w_look * np.nan_to_num(np.clip(gap, 0, 1))
                if trk.missed_steps:
                    far = look_distance(trk.look, seen) > c.look_veto_lost
                    away = np.linalg.norm(b[:, :2] - trk.last_obs[:2], axis=1)
                    far &= away > c.look_veto_near * trk.last_obs[3]
                    out[k, far] = BLOCKED     # comparisons with NaN are False
        return out

    def _match_parts(self, det, z, r, unmatched, free, strong) -> None:
        """People whose legs come and go: hidden behind a car, or lost in glare.

        The box then changes height but the head stays put. Compare the tops, and
        while only a part is visible keep the full size known from before.
        """
        c = self.cfg
        ti = [i for i in np.flatnonzero(unmatched)
              if self.tracks[i].group == Group.PERSON and self.tracks[i].lost_for <= 1.0 + self._dt]
        di = np.flatnonzero(free & strong & (det.groups == Group.PERSON))
        if not len(ti) or not len(di):
            return
        cost = np.full((len(ti), len(di)), BLOCKED)
        for a, i in enumerate(ti):
            # Shape from the last sighting, place from the prediction
            x, y, w, h = *self.kf.pos[i, :2], *self.tracks[i].last_obs[2:]
            tall = np.maximum(h, z[di, 3])
            share = np.minimum(h, z[di, 3]) / tall
            top = np.abs((z[di, 1] - z[di, 3] / 2) - (y - h / 2)) / tall
            side = np.abs(z[di, 0] - x) / tall
            fits = ((share >= c.part_min) & (share < 0.8) & (top < c.part_align)
                    & (side < c.part_align)
                    & ~self._out_of_place([i], self.kf.pos[[i]], z[di])[0])
            cost[a, fits] = (top + side)[fits]
        for a, b in zip(*assign(cost, 1.0)):
            i, d = ti[a], di[b]
            _, _, w, h = self.tracks[i].last_obs
            box = z[d].copy()
            if box[3] < h:                         # only the upper part: keep full size
                box[1] += (h - box[3]) / 2
                box[2:] = w, h
            else:                                  # the rest came into view: adopt it
                self.kf.pos[i] = box
                self.kf.vel[i, 2:] = 0.0
                self.tracks[i].saved = self.kf.take(slice(i, i + 1))
            z[d], r[d] = box, r[d] * 4
            self._observe(i, det, z, r, d, True)
            unmatched[i] = free[d] = False

    def _flipped(self, tracks: list[Track], turn: np.ndarray, b: np.ndarray) -> np.ndarray:
        """A moving car cannot be heading the other way one frame later."""
        c = self.cfg
        rigid = np.array([not c.groups[t.group].can_flip for t in tracks])
        bad = rigid[:, None] & (turn > c.flip_error)
        for k, trk in enumerate(tracks):
            if not trk.motions or self.t - trk.motions[-1].time > c.reversal_window_s + self._dt:
                continue
            v, step = trk.motions[-1].velocity, b[:, :2] - trk.last_obs[:2]
            dist = np.linalg.norm(step, axis=1)
            cos = step @ v / np.maximum(dist * np.linalg.norm(v), 1e-9)
            bad[k] |= ((np.arccos(np.clip(cos, -1, 1)) / np.pi > c.back_error)
                       & (dist > c.back_min_move * trk.last_obs[3]))
        return bad

    # --------------------------------------------------------------- lifecycle
    def _observe(self, i, det, z, r, d, strong: bool) -> None:
        trk, row = self.tracks[i], slice(i, i + 1)
        zi, ri = z[d:d + 1], r[d:d + 1]
        if trk.missed_steps and not trk.parked and trk.lost_for >= self.cfg.repair_min_s:
            self._repair(i, zi, ri)
        state = self.kf.take(row)
        kalman.update(state, zi, ri)
        self.kf.put(row, state)
        self._learn_look(trk, d)
        self._record(trk, state, zi[0], float(det.scores[d]), int(det.class_ids[d]), strong)

    def _learn_look(self, trk: Track, d: int) -> None:
        if self._looks is None or np.isnan(self._looks[d]).all():
            return
        new = self._looks[d]
        trk.look = new if trk.look is None else blend(trk.look, new, self.cfg.look_memory)

    def _repair(self, i, zi, ri) -> None:
        """OC-SORT re-update: rewind to the last real observation and replay a
        straight path to the new one, discarding drift built up while hidden."""
        c, trk = self.cfg, self.tracks[i]
        n = min(trk.missed_steps + 1, c.repair_max_steps)
        dt = (self.t - trk.last_time) / n
        psd = np.array([c.groups[trk.group].accel_psd])
        state, start = trk.saved, trk.last_obs
        for k in range(1, n + 1):
            kalman.predict(state, dt, psd, c.size_psd_ratio)
            if k < n:                      # the real update follows in _observe
                kalman.update(state, start + (zi - start) * k / n, ri)
        self.kf.put(slice(i, i + 1), state)

    def _record(self, trk: Track, state, box, score, class_id, strong) -> None:
        c, t = self.cfg, self.t
        trk.score = score if not trk.votes else 0.8 * trk.score + 0.2 * score
        trk.votes = {k: 0.95 * v for k, v in trk.votes.items()}
        trk.votes[class_id] = trk.votes.get(class_id, 0.0) + score
        if trk.missed_steps:
            trk.run.clear()
            trk.slow_since = None
        trk.run.append((t, box.copy()))
        trk.lost_for = trk.paused_for = 0.0
        trk.missed_steps = 0
        trk.saved = state.take(slice(None))
        trk.history.append((t, box.copy()))
        while len(trk.history) > 2 and t - trk.history[1][0] > 2 * c.direction_span_s:
            trk.history.popleft()

        if not trk.travelled:              # one sudden jump is an ID hopping to a neighbour
            if len(trk.history) > 1:
                trk.jump = max(trk.jump, self._travel(trk.history[-2][1], box))
            trk.travelled = (self._travel(trk.first_box, box) - trk.jump
                             >= c.groups[trk.group].min_travel)
        if c.groups[trk.group].parked_lost_s is not None:
            if (trk.still_since is None or np.linalg.norm(box[:2] - trk.still_since[1][:2])
                    > c.parked_max_move * box[3]):
                trk.still_since = (t, box.copy())
            trk.parked = t - trk.still_since[0] >= c.parked_after_s

        if not trk.confirmed:
            if strong:                     # weak boxes keep a candidate alive only
                trk.hits.append(t)
            while trk.hits and t - trk.hits[0] > c.confirm_window_s + 1e-6:
                trk.hits.popleft()
            if len(trk.hits) >= (c.shadow_hits if self._is_shadow(trk, box) else c.confirm_hits):
                self._name(trk)

    def _travel(self, a: np.ndarray, b: np.ndarray) -> float:
        """How far a box has moved, in heights. Both opposite edges must have moved the same
        way: when something passes in front, only one edge shifts. An edge on the picture's
        border cannot move, so there the other edge decides."""
        lo = (b[:2] - b[2:] / 2) - (a[:2] - a[2:] / 2)
        hi = (b[:2] + b[2:] / 2) - (a[:2] + a[2:] / 2)
        step = np.where(lo * hi > 0, np.minimum(abs(lo), abs(hi)), 0.0)
        if self._frame is not None:
            near = 0.01 * self._frame
            cut_lo = np.minimum(a[:2] - a[2:] / 2, b[:2] - b[2:] / 2) <= near
            cut_hi = np.maximum(a[:2] + a[2:] / 2, b[:2] + b[2:] / 2) >= self._frame - near
            step = np.where(cut_lo & ~cut_hi, abs(hi), np.where(cut_hi & ~cut_lo, abs(lo), step))
        return float(np.hypot(*step) / min(a[3], b[3]))

    def _neighbours(self, i: int) -> dict[int, np.ndarray]:
        """Who was in front of track i, or behind it, when it was last seen, and where it
        was from them. Merely standing near counts for nothing: in a busy street that is
        everyone."""
        a = self.tracks[i].last_obs
        return {t.id: a[:2] - t.last_obs[:2] for t in self.tracks
                if t is not self.tracks[i] and t.confirmed and t.group == Group.PERSON
                and self._touching(a, t.last_obs) >= self.cfg.hidden_share}

    def _touching(self, a: np.ndarray, b: np.ndarray) -> float:
        """Share of box a that lies on box b, both a tenth wider than they are."""
        w = min(a[2], b[2]) * 1.2
        w = min(w, (a[2] + b[2]) * 0.6 - abs(a[0] - b[0]))
        h = min(a[3], b[3], (a[3] + b[3]) / 2 - abs(a[1] - b[1]))
        return max(0.0, w) * max(0.0, h) / (a[2] * a[3])

    def _name(self, trk: Track) -> None:
        """Give a new track its ID. Someone who vanished behind a friend and comes out
        from behind that friend gets the old one: newcomers arrive from elsewhere. With
        several candidates, clothes and the place next to the friend decide."""
        c, best, best_d = self.cfg, None, np.inf
        if trk.group == Group.PERSON:
            here = {t.id: trk.first_box[:2] - t.last_obs[:2] for t in self.tracks if t.confirmed and t.group == Group.PERSON
                    and not t.missed_steps
                    and self._touching(trk.first_box, t.last_obs) >= c.hidden_share}
            waiting = [t for t in self.tracks if t.confirmed and t.group == Group.PERSON
                       and t.lost_for >= c.rejoin_after_s]
            for old in self._gone + waiting:
                friends = (old.beside.keys() & here.keys()) - {old.id}
                if self.t - old.last_time > c.rejoin_s or not friends:
                    continue
                d = c.look_veto_lost                    # clothes not visible: could be anyone
                if old.look is not None and trk.look is not None:
                    known = float(look_distance(old.look, trk.look[None])[0])
                    d = d if np.isnan(known) else known
                d += c.w_place * min(np.linalg.norm(here[f] - old.beside[f]) for f in friends) \
                    / trk.first_box[3]
                if d <= c.rejoin_max and d < best_d:
                    best, best_d = old, d
        if best is None:
            trk.id, self._next_id = self._next_id, self._next_id + 1
            return
        trk.id, best.id = best.id, 0            # the old track, if still waiting, ends here
        best.lost_for = np.inf
        self._gone = [t for t in self._gone if t is not best]

    def _is_shadow(self, trk: Track, box: np.ndarray) -> bool:
        """Mostly on top of someone already tracked: likely the same person twice."""
        for i, other in enumerate(self.tracks):
            if other is trk or not other.confirmed or other.group != trk.group or other.missed_steps:
                continue
            p = self.kf.pos[i]
            wh = np.minimum(box[2:], np.minimum(p[2:], (box[2:] + p[2:]) / 2 - np.abs(box[:2] - p[:2])))
            if np.clip(wh, 0, None).prod() > self.cfg.shadow_share * min(box[2:].prod(), p[2:].prod()):
                return True
        return False

    def _split_reversed(self) -> None:
        """Undo a wrong match that single frames cannot reveal.

        Two ways it happens: one box covers two passing vehicles and then slides
        onto the other one, or a vehicle vanishes behind a tree and another comes
        out from the same spot. Either way the ID abruptly changes direction. The
        old ID goes back to where it was; the vehicle now in view gets its own.
        """
        c = self.cfg
        for i, trk in enumerate(list(self.tracks)):
            if c.groups[trk.group].can_flip or not trk.observed or not trk.confirmed:
                continue
            t, box = trk.run[-1]
            start = next(((s, b) for s, b in reversed(trk.run)
                          if t - s >= c.reversal_window_s - 1e-6), None)
            if start is None:
                continue
            v = (box[:2] - start[1][:2]) / (t - start[0])
            speed = np.linalg.norm(v) / box[3]
            if speed >= c.reversal_slow:
                trk.slow_since = None
            elif trk.slow_since is None:
                trk.slow_since = start[0]
            elif t - trk.slow_since >= c.reversal_stop_s:
                trk.motions.clear()
            if speed < c.reversal_speed:
                continue
            while trk.motions and t - trk.motions[0].time > c.reversal_memory_s:
                trk.motions.popleft()
            old = next((m for m in reversed(trk.motions) if self._opposite(v, m.velocity)), None)
            if old is not None:
                self._split(i, trk, old, start[0])
            else:
                trk.motions.append(Motion(v, t, trk.saved.take(slice(None)), tuple(trk.history),
                                          dict(trk.votes), trk.score))

    def _opposite(self, a: np.ndarray, b: np.ndarray) -> bool:
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        return bool(np.arccos(np.clip(cos, -1, 1)) / np.pi > self.cfg.flip_error)

    def _split(self, i: int, trk: Track, old: Motion, since: float) -> None:
        new = Track(group=trk.group, first_seen=since, id=self._next_id, score=trk.score,
                    hits=trk.hits, saved=trk.saved, votes=trk.votes, travelled=True)
        self._next_id += 1
        new.history = type(trk.history)(o for o in trk.history if o[0] >= since)
        new.run.extend(o for o in trk.run if o[0] >= since)
        self.tracks[i] = new                    # keeps this Kalman row

        trk.saved, trk.history = old.state.take(slice(None)), type(trk.history)(old.history)
        trk.votes, trk.score = dict(old.votes), old.score
        trk.lost_for = self.t - old.time
        trk.missed_steps = max(1, round(trk.lost_for / self._dt))
        trk.parked, trk.still_since, trk.slow_since = False, None, None
        trk.motions.clear()
        trk.run.clear()
        self.tracks.append(trk)
        back = old.state.take(slice(None))
        kalman.predict(back, max(trk.lost_for, 1e-3),
                       np.array([self.cfg.groups[trk.group].accel_psd]), self.cfg.size_psd_ratio)
        self.kf = self.kf.append(back)

    def _drop_exited(self, frame_size) -> None:
        """End tracks that have had time to leave the picture completely.

        Uses the trailing edge of the box: once the front is cut off by the frame,
        the box centre moves at only half the true speed, the trailing edge does not.
        """
        c, keep = self.cfg, []
        for i, trk in enumerate(self.tracks):
            now, (t1, last) = self.t, trk.history[-1]
            t0, first = trk.history[0]
            for axis in (0, 1):
                for side in (-1, 1):       # leaving via left/top, right/bottom
                    tail = last[axis] - side * last[axis + 2] / 2
                    moved = side * (tail - (first[axis] - side * first[axis + 2] / 2))
                    if t1 <= t0 or moved < c.direction_min_move * last[3]:
                        continue
                    left = frame_size[axis] - tail if side > 0 else tail
                    if now - t1 > max(left, 0) / (moved / (t1 - t0)):
                        trk.exited = True
            if not trk.exited:
                keep.append(i)
        if len(keep) < len(self.tracks):
            self.tracks = [self.tracks[i] for i in keep]
            self.kf = self.kf.take(keep)

    def _remove_dead(self) -> None:
        c, keep = self.cfg, []
        for i, trk in enumerate(self.tracks):
            g = c.groups[trk.group]
            limit = (c.tentative_lost_s if not trk.confirmed
                     else g.parked_lost_s if trk.parked else g.lost_s)
            if trk.lost_for <= limit + 1e-6:
                keep.append(i)
            elif trk.confirmed and trk.group == Group.PERSON and trk.beside:
                self._gone.append(trk)
        self._gone = [t for t in self._gone if self.t - t.last_time <= c.rejoin_s]
        if len(keep) < len(self.tracks):
            self.tracks = [self.tracks[i] for i in keep]
            self.kf = self.kf.take(keep)

    def _start_tracks(self, det, z, r, idx) -> None:
        c = self.cfg
        seen = [i for i, t in enumerate(self.tracks) if t.observed]
        if len(idx) and seen:
            same = np.array([self.tracks[i].group for i in seen])[:, None] == det.groups[idx][None]
            overlap = np.where(same, iou(self.kf.pos[seen], z[idx]), 0.0)
            idx = idx[overlap.max(0) < c.birth_max_iou]
        if not len(idx):
            return
        groups = [Group(int(g)) for g in det.groups[idx]]
        new = kalman.initiate(z[idx], r[idx], np.array([c.groups[g].v0_std for g in groups]),
                              c.size_v0_ratio)
        self.kf = self.kf.append(new)
        for k, (d, g) in enumerate(zip(idx, groups)):
            trk = Track(group=g, first_seen=self.t, first_box=z[d].copy())
            self.tracks.append(trk)
            self._learn_look(trk, d)
            self._record(trk, new.take(slice(k, k + 1)), z[d], float(det.scores[d]),
                         int(det.class_ids[d]), True)

    # ------------------------------------------------------------ PTZ hook (v2)
    def _apply_warp(self, m: np.ndarray) -> None:
        """Move all stored geometry into the new frame. Rotation is applied to
        positions but not covariance, which is fine for small rotations."""
        a, shift = m[:, :2], m[:, 2]
        s = np.sqrt(abs(np.linalg.det(a)))

        def box(b):
            return np.concatenate([b[..., :2] @ a.T + shift, b[..., 2:] * s], axis=-1)

        def state(k: KalmanState):
            k.pos = box(k.pos)
            k.vel = np.concatenate([k.vel[:, :2] @ a.T, k.vel[:, 2:] * s], axis=-1)
            k.cov = k.cov * s * s

        state(self.kf)
        for trk in self.tracks:
            state(trk.saved)
            if trk.first_box is not None:
                trk.first_box = box(trk.first_box)
            trk.history = type(trk.history)((t, box(b)) for t, b in trk.history)
            trk.run = type(trk.run)(((t, box(b)) for t, b in trk.run), maxlen=trk.run.maxlen)
            trk.motions.clear()
            if trk.still_since is not None:
                trk.still_since = (trk.still_since[0], box(trk.still_since[1]))
