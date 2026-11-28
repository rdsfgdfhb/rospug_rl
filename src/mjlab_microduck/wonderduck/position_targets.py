"""Position target conversion shared by training and CPU replay."""

import math


def quantize_position_targets(targets, *, floor, clamp):
    """Convert array goals through HX counts using the supplied array operations."""
    counts = clamp(floor(4096 * (math.pi - targets) / math.tau + .5), 0, 4095)
    return math.pi - counts * math.tau / 4096
