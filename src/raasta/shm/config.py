"""Settings of the monitor. Values marked PLACEHOLDER were chosen on the two public test datasets and need review
on a monitored Indian bridge before any alarm is acted on."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ShmConfig:
    # -- movable bridges: what an opening is -----------------------------------------------------
    open_deg: float = 2.0  # the leaf is moving or open beyond this angle from its resting angle
    closed_deg: float = (
        0.3  # within this of the resting angle the leaf is closed (the zero of every strain change)
    )
    #: the resting angle is the median reading within this of zero (the Vänersborg inclinometer rests near -1.05°)
    rest_search_deg: float = 3.0
    merge_gap_s: float = 5.0  # openings closer than this are one event
    min_event_s: float = 2.0
    reference_s: float = 60.0  # closed samples within this time before (else after) the opening
    angle_bins_deg: tuple[float, ...] = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75)
    min_bin_s: float = 0.5  # a bin needs this much data to count
    speed_min_deg_s: float = 0.2  # slower than this the leaf is held, not raised or lowered
    smooth_s: float = 0.5  # angle smoothing before the speed is taken
    # -- sensor faults ---------------------------------------------------------------------------
    flat_share: float = (
        0.01  # a channel whose spread is under 1 % of the typical channel's is flat (dead)
    )
    max_missing_share: float = 0.5  # a channel missing more than half its samples is not used
    # -- vibration -------------------------------------------------------------------------------
    psd_window_s: float = 8.0
    mode_search_hz: tuple[float, float] = (2.0, 40.0)
    mode_half_band_hz: float = 0.5
    #: frequency bands of the neighbour ratios (Hz)
    trans_bands: tuple[tuple[float, float], ...] = ((5.0, 15.0), (15.0, 30.0), (30.0, 50.0))
    pair_position_tol_m: float = 0.1  # sensors this close along the span are at the same section
    # -- free vibration after a vehicle has left (road bridges) ------------------------------------------
    envelope_s: float = (
        0.25  # vibration level measured over windows this long, all accelerometers together
    )
    pass_min_ratio: float = (
        4.0  # a vehicle pass peaks at least this many times the background level
    )
    pass_min_gap_s: float = 3.0  # passes closer than this are one
    free_drop: float = (
        0.5  # free vibration starts once the level has fallen to this share of the peak
    )
    free_max_s: float = 3.0
    free_min_s: float = 1.5
    free_floor_ratio: float = (
        2.0  # and ends when the level falls under this many times the background
    )
    # -- normal behaviour and alarms (PLACEHOLDER) -----------------------------------------------
    min_load: float = 20.0  # µm/m: angle bands where the gauge's healthy change is smaller do not enter its load factor
    min_bands: int = 3  # a load factor needs this many bands
    #: smallest spread assumed for a factor (load factor 0.2 %, shape component 0.01, frequency 0.05 Hz)
    abs_floor: dict[str, float] = field(
        default_factory=lambda: {"load": 0.002, "shape": 0.01, "freq": 0.05, "trans": 0.02}
    )
    #: healthy patterns removed: principal components up to this share of the healthy variation, at most this many
    common_mode_var: float = 0.7
    max_common_modes: int = 3
    residual_floor: float = 0.5  # smallest residual spread, in units of the factor's healthy spread
    pattern_clip: float = 4.0  # robust z capped at this while the healthy patterns are learnt
    threshold: float = 6.0  # a sensor is unusual above this score ...
    threshold_quantile: float = (
        0.9  # ... or above margin x this quantile of healthy events' scores (left out), if higher
    )
    threshold_margin: float = 1.5
    #: a sensor unusual in more than this share of the healthy period's own events is unreliable and set aside
    max_unusual_share: float = 0.05
    persist: int = 2  # an alarm needs the same sensor unusual in this many events in a row
    # -- what the healthy period lets the monitor see ----------------------------------------------
    session_gap_h: float = (
        0.5  # healthy events further apart than this belong to different sessions
    )
    min_sessions: int = (
        5  # fewer healthy sessions than this: normal variation between sessions is barely known
    )
    min_temperature_span_c: float = (
        10.0  # a healthy period covering less of the weather than this is warned of
    )
    min_baseline_events: int = 5
    top_sensors: int = 3
    #: name a sensor in an alarm when it explains at least this share of what the top sensor explains
    #: (on Vänersborg and the simulations the changed members explain half or more, the rest 15 % or less)
    name_share: float = 0.25
