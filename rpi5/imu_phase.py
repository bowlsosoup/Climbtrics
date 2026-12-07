"""Per-axis waveform phases from unique synchronized acceleration samples."""

from collections import deque
from dataclasses import dataclass, field
from math import exp

PHASE_NEUTRAL_M_S2 = 0.65
PHASE_MIN_PEAK_M_S2 = 1.5
PHASE_MIN_PROMINENCE_M_S2 = 0.8
PHASE_SETTLE_S = 0.07
PHASE_MAX_GAP_S = 0.25
PHASE_MAX_EPISODE_S = 3.0
MIDPOINT_PEAK_COUNT = 3
MIDPOINT_PEAK_MAX_AGE_S = 3.0
MIDPOINT_MIN_SWING_M_S2 = 1.25


@dataclass
class PeakMidpoint:
    """Confirm alternating extrema without depending on the current midpoint."""

    highs: deque = field(default_factory=lambda: deque(maxlen=MIDPOINT_PEAK_COUNT))
    lows: deque = field(default_factory=lambda: deque(maxlen=MIDPOINT_PEAK_COUNT))
    cycles: deque = field(default_factory=lambda: deque(maxlen=MIDPOINT_PEAK_COUNT))
    direction: int = 0
    extreme: tuple[float, float] | None = None
    segment_start: float = float("-inf")

    def update(self, stamp, value, *, gap=False):
        for peaks in (self.highs, self.lows):
            while peaks and stamp - peaks[0][0] > MIDPOINT_PEAK_MAX_AGE_S:
                peaks.popleft()
        while self.cycles and stamp - self.cycles[0][1][0] > MIDPOINT_PEAK_MAX_AGE_S:
            self.cycles.popleft()
        if self.extreme is None or gap:
            self.segment_start = stamp
            self.extreme = stamp, value
            self.direction = 0
            return
        difference = value - self.extreme[1]
        swing = MIDPOINT_MIN_SWING_M_S2
        if self.highs and self.lows:
            typical_range = self._mean(self.highs) - self._mean(self.lows)
            swing = max(swing, 0.22 * typical_range)
        if self.direction == 0:
            if abs(difference) >= swing:
                self.direction = 1 if difference > 0 else -1
                self.extreme = stamp, value
        elif difference * self.direction > 0:
            self.extreme = stamp, value
        elif -difference * self.direction >= swing:
            peaks = self.highs if self.direction == 1 else self.lows
            peaks.append(self.extreme)
            if self.direction == -1 and self.highs:
                high, low = self.highs[-1], self.extreme
                if high[0] >= self.segment_start and 0 < low[0] - high[0] <= PHASE_MAX_EPISODE_S and high[1] - low[1] >= swing:
                    self.cycles.append((high, low))
            self.direction = -self.direction
            self.extreme = stamp, value

    @staticmethod
    def _mean(peaks):
        return sum(value for _, value in peaks) / len(peaks)

    @property
    def average(self):
        if not self.cycles:
            return None
        # A complete peak-to-trough pair contributes one midpoint. Larger, newer
        # swings have more weight than older or shallow ripples.
        weighted_sum, weight_sum = 0.0, 0.0
        for age, (high, low) in enumerate(reversed(self.cycles)):
            upper, lower = high[1], low[1]
            weight = (upper - lower) / (2 ** age)
            weighted_sum += weight * (upper + lower) / 2
            weight_sum += weight
        return weighted_sum / weight_sum


@dataclass
class AxisPhase:
    resting_average: float
    midpoint: PeakMidpoint = field(default_factory=PeakMidpoint)
    last_time: float | None = None
    last_value: float | None = None
    polarity: int = 0
    lobe: int = 1
    extreme_time: float | None = None
    extreme_value: float | None = None
    confirmed: bool = False
    neutral_since: float | None = None
    episode_start: float | None = None
    events: dict = field(default_factory=dict)
    phase: str = "idle"

    @property
    def average(self):
        midpoint = self.midpoint.average
        return midpoint if midpoint is not None else self.resting_average

    def update(self, stamp, value):
        """Advance one live sample and return events confirmed by that sample."""
        if self.last_time is not None and stamp <= self.last_time:
            return []
        dt = 0 if self.last_time is None else stamp - self.last_time
        if dt > PHASE_MAX_GAP_S or (
            self.episode_start is not None and stamp - self.episode_start > PHASE_MAX_EPISODE_S
        ):
            self.polarity, self.lobe, self.neutral_since = 0, 1, None
            self.last_value = None
            self.episode_start = None
            self.phase = "idle"
        self.last_time = stamp
        self.midpoint.update(stamp, value, gap=dt > PHASE_MAX_GAP_S)
        rest_delta = value - self.resting_average
        quiet_at_rest = abs(rest_delta) <= PHASE_NEUTRAL_M_S2 and (
            self.last_value is None or abs(value - self.last_value) <= PHASE_NEUTRAL_M_S2 / 2
        )
        delta = value - self.average
        sign = 1 if delta > PHASE_NEUTRAL_M_S2 else -1 if delta < -PHASE_NEUTRAL_M_S2 else 0
        new_events = []

        def record(kind, time, level, polarity):
            event = {"kind": kind, "time": time, "value": level, "sign": polarity, "confirmed_at": stamp}
            self.events[kind] = event
            new_events.append(event)

        if self.polarity == 0:
            if sign and not quiet_at_rest:
                self.polarity, self.lobe = sign, 1
                self.extreme_time, self.extreme_value = stamp, value
                self.confirmed = False
                self.episode_start = stamp
                self.phase = "first lobe"
            elif quiet_at_rest:
                # Preserve a separate resting reference when the waveform has no recent peaks.
                self.resting_average += (1 - exp(-dt / 2.0)) * rest_delta
        else:
            amplitude = self.polarity * (self.extreme_value - self.average)
            height = self.polarity * delta
            if height > amplitude:
                self.extreme_time, self.extreme_value = stamp, value
                amplitude = height
                self.confirmed = False
            elif not self.confirmed and amplitude >= PHASE_MIN_PEAK_M_S2:
                if amplitude - height >= max(PHASE_MIN_PROMINENCE_M_S2, 0.12 * amplitude):
                    kind = "first peak" if self.lobe == 1 else "inverse peak"
                    record(kind, self.extreme_time, self.extreme_value, self.polarity)
                    self.confirmed = True
                    self.phase = kind
            crossing = (
                self.last_value is not None and self.polarity * (self.last_value - self.average) > 0
                and height <= 0
            )
            if crossing and self.confirmed and self.lobe == 1:
                fraction = (self.last_value - self.average) / (self.last_value - value)
                record("midpoint crossing", stamp - dt * (1 - fraction), self.average, -self.polarity)
                self.phase = "midpoint crossing"
            if sign and sign != self.polarity:
                self.lobe = 2 if self.lobe == 1 and self.confirmed else 1
                self.polarity = sign
                self.extreme_time, self.extreme_value = stamp, value
                self.confirmed, self.neutral_since = False, None
                self.phase = "inverse lobe" if self.lobe == 2 else "first lobe"
                if self.lobe == 1:
                    self.episode_start = stamp
            elif sign == 0 or quiet_at_rest:
                if self.neutral_since is None:
                    self.neutral_since = stamp
                if stamp - self.neutral_since >= PHASE_SETTLE_S:
                    record("settled", stamp, value, 0)
                    self.polarity, self.lobe, self.phase = 0, 1, "settled"
                    self.neutral_since = None
                    self.episode_start = None
            else:
                self.neutral_since = None
        self.last_value = value
        return new_events

    def snapshot(self):
        first = self.events.get("first peak")
        crossing = self.events.get("midpoint crossing")
        inverse = self.events.get("inverse peak")
        matching_cross = (
            crossing and first and crossing["time"] >= first["time"]
            and (self.episode_start is None or first["time"] >= self.episode_start)
        )
        return {
            "average": self.average, "resting_average": self.resting_average,
            "average_method": "paired_peak_midpoint" if self.midpoint.average is not None else "resting_fallback",
            "midpoint_pairs": tuple(self.midpoint.cycles),
            "upper_peaks": tuple(self.midpoint.highs), "lower_peaks": tuple(self.midpoint.lows),
            "phase": self.phase, "lobe_sign": self.polarity,
            "peak_to_cross_s": crossing["time"] - first["time"] if matching_cross else None,
            "cross_to_inverse_s": (
                inverse["time"] - crossing["time"]
                if inverse and matching_cross and inverse["time"] >= crossing["time"] else None
            ),
            "events": tuple(self.events.values()),
        }


class WaveformMonitor:
    def __init__(self, baseline):
        self.axes = {name: AxisPhase(float(value)) for name, value in zip("XYZ", baseline)}

    def update(self, samples):
        events = []
        for timestamp, vector in samples:
            for (axis, state), value in zip(self.axes.items(), vector):
                events.extend((axis, event) for event in state.update(timestamp, float(value)))
        return events

    def snapshot(self):
        return {axis: state.snapshot() for axis, state in self.axes.items()}
