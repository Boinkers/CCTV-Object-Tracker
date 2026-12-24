"""Every tunable number. Times are seconds; lengths are fractions of box height."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class SceneMode(IntEnum):
    COLOUR = 0
    LOW_LIGHT = 1
    IR = 2


class Group(IntEnum):
    """Association never crosses groups; class flicker inside one is harmless."""
    PERSON = 0
    VEHICLE = 1


@dataclass(frozen=True)
class ModeParams:
    high: float          # stage-1 score, also the score needed to start a track
    low: float           # below this a detection is ignored
    k_pos: float = 1.0   # measurement-noise multiplier, centre
    k_size: float = 1.0  # measurement-noise multiplier, width/height (bloom)


@dataclass(frozen=True)
class GroupParams:
    accel_psd: float     # process noise q, in heights^2 / s^3
    v0_std: float        # initial speed uncertainty, heights / s
    lost_s: float = 3.0
    parked_lost_s: float | None = None   # None: this group never "parks"
    can_flip: bool = True                # may reverse heading between two frames
    max_size_ratio: float = 2.0          # largest believable height change
    max_speed: float | None = None       # heights / s, limit when found again after a gap


@dataclass(frozen=True)
class TrackerConfig:
    modes: dict[SceneMode, ModeParams] = field(default_factory=lambda: {
        SceneMode.COLOUR: ModeParams(high=0.50, low=0.10),
        SceneMode.LOW_LIGHT: ModeParams(high=0.40, low=0.10, k_pos=1.5, k_size=2.0),
        SceneMode.IR: ModeParams(high=0.40, low=0.10, k_pos=2.0, k_size=3.0),
    })
    groups: dict[Group, GroupParams] = field(default_factory=lambda: {
        Group.PERSON: GroupParams(accel_psd=0.7, v0_std=1.5, max_size_ratio=1.5, max_speed=2.5),
        Group.VEHICLE: GroupParams(accel_psd=6.0, v0_std=6.0, parked_lost_s=30.0, can_flip=False),
    })

    # Kalman
    meas_std: float = 0.05        # sigma of a box edge, in heights
    score_noise: float = 2.0      # alpha in 1 + alpha * (1 - score)
    size_psd_ratio: float = 0.05  # size changes far more slowly than position
    size_v0_ratio: float = 0.15

    blocked_noise: float = 0.25   # extra sigma, share of box size, when partly hidden
    blocked_reach: float = 0.15   # how close a nearer box must be to count as in front

    # Association
    gate: float = 9.21            # chi-square, 2 dof, 99 %
    w_iou: float = 0.50
    w_motion: float = 0.35
    w_direction: float = 0.15
    w_stale: float = 0.70         # a hidden track loses to a visible rival
    leave_free: float = 1.3       # price of leaving a track unmatched
    max_cost_high: float = 0.95
    max_cost_low: float = 0.70
    max_width_ratio: float = 2.0  # weak boxes: a sudden sliver belongs to something else
    place_max: float = 0.20       # how far head and feet may both be off, in heights
    place_grow: float = 1.0       # more for each second hidden
    low_max_lost_s: float = 0.5   # weak boxes only extend recently seen tracks
    last_seen_min_iou: float = 0.30
    part_min: float = 0.35        # smallest visible share of a person still recognised
    part_align: float = 0.20      # head and middle must line up this well, in heights
    direction_span_s: float = 0.6
    direction_min_move: float = 0.25
    flip_error: float = 0.67      # heading change / 180 deg that counts as a flip
    back_error: float = 0.5       # stricter: a fast car never steps back at all
    back_min_move: float = 0.25

    # Reversal: a moving vehicle that suddenly travels the other way is another vehicle
    reversal_window_s: float = 0.4   # motion is measured over this time
    reversal_speed: float = 0.8      # heights/s, needed both before and after
    reversal_memory_s: float = 2.5   # how far back an opposite heading counts
    reversal_slow: float = 0.3       # a vehicle seen slower than this...
    reversal_stop_s: float = 1.0     # ...for this long may really turn back

    # Clothing colours (people, colour pictures only)
    w_look: float = 1.5
    look_same: float = 0.30          # typical distance for the same person
    look_range: float = 0.35         # this much further apart costs the full weight
    look_veto_lost: float = 0.45     # clearly someone else, for a person who was hidden
    look_memory: float = 0.9         # share of the old signature kept per clean view

    # People hidden behind each other
    rejoin_s: float = 60.0           # who vanished behind a friend may come out from there this late
    rejoin_after_s: float = 0.5      # and not sooner: until then the normal matching decides
    hidden_share: float = 0.4        # of their box on the friend's box, when lost and when back
    w_place: float = 0.15            # cost per height away from the old place beside the friend
    rejoin_max: float = 0.70

    # Background that looks like a person
    backdrop_alike: float = 0.93     # likeness to an earlier picture; real arrivals stay below 0.90
    backdrop_times: int = 3          # earlier pictures needed
    backdrop_age_s: float = 4.0      # at least this old
    backdrop_memory_s: float = 60.0  # as long as adapters/background.py keeps pictures

    # Lifecycle
    shadow_hits: int = 8             # hits needed by a newcomer on top of a known person
    shadow_share: float = 0.6
    confirm_hits: int = 3
    confirm_window_s: float = 2.0
    tentative_lost_s: float = 1.0
    birth_max_iou: float = 0.70   # no new track on top of one just matched
    parked_after_s: float = 5.0
    parked_max_move: float = 0.30
    repair_min_s: float = 0.5     # shorter gaps need no repair
    repair_max_steps: int = 20

    # Day/night switching
    switch_noise: float = 2.0
    max_paused_s: float = 5.0
