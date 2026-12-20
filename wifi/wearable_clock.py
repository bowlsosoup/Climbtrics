"""Map wearable uptime onto the Pi monotonic clock."""

import math
from dataclasses import dataclass

CLOCK_FIT_MIN_SPAN_S = 180
CLOCK_FIT_MAX_RATE_ERROR = 300e-6
CLOCK_FIT_HISTORY = 16


@dataclass(frozen=True)
class ClockObservation:
    device_s: float
    offset_s: float
    uncertainty_s: float
    measured_at: float
    replies: int
    best_rtt_s: float
    protocol: str


@dataclass(frozen=True)
class ClockFit:
    observations: tuple[ClockObservation, ...]
    offset_s: float
    rate_error: float

    def host_time(self, device_s):
        return (device_s + self.offset_s
                + (device_s - self.observations[-1].device_s) * self.rate_error)


def update_clock_fit(previous, observation):
    """Use recent offset measurements to fit drift over a multi-minute span."""
    history = previous.observations if previous else ()
    if history and observation.device_s <= history[-1].device_s:
        history = ()
    history = (*history, observation)[-CLOCK_FIT_HISTORY:]
    rate_error = previous.rate_error if previous and len(history) > 1 else 0.0
    offset = observation.offset_s
    if len(history) >= 3 and observation.device_s - history[0].device_s >= CLOCK_FIT_MIN_SPAN_S:
        # Weight precise exchanges more heavily, with a floor to account for
        # bias from link asymmetry and scheduling.
        x = [item.device_s - observation.device_s for item in history]
        y = [item.offset_s - observation.offset_s for item in history]
        weights = [1 / max(item.uncertainty_s, .002) ** 2 for item in history]
        total = math.fsum(weights)
        mean_x = math.fsum(w * t for w, t in zip(weights, x)) / total
        mean_y = math.fsum(w * t for w, t in zip(weights, y)) / total
        covariance = math.fsum(w * (a - mean_x) * (b - mean_y)
                              for w, a, b in zip(weights, x, y))
        variance = math.fsum(w * (a - mean_x) ** 2 for w, a in zip(weights, x))
        candidate = covariance / variance
        if abs(candidate) <= CLOCK_FIT_MAX_RATE_ERROR:
            rate_error = candidate
        correction = mean_y - rate_error * mean_x
        uncertainty = observation.uncertainty_s
        offset += max(-uncertainty, min(uncertainty, correction))
    return ClockFit(history, offset, rate_error)
