"""Detect when new images look different from the training images.

A model cannot notice by itself that a lamp is broken or a lens is dirty. It only
returns wrong scores. So the service compares simple image statistics of the most
recent images with those of the training images.
"""

from __future__ import annotations

import statistics
import threading
from collections import deque
from collections.abc import Mapping, Sequence

# A shift of 10% did not cause more mistakes in the robustness test, one of 30% did.
MAX_RELATIVE_SHIFT = 0.15


class DriftMonitor:
    """Compare a sliding window of image statistics with the training images."""

    def __init__(
        self, reference: Mapping[str, Sequence[float]], window: int = 50
    ) -> None:
        self._reference = {
            name: statistics.median(values) for name, values in reference.items()
        }
        self._recent = {name: deque(maxlen=window) for name in self._reference}
        self._window = window
        self._lock = threading.Lock()

    def add(self, values: Mapping[str, float]) -> None:
        """Add the statistics of one image."""
        with self._lock:
            for name, recent in self._recent.items():
                recent.append(values[name])

    def scores(self) -> dict[str, float]:
        """Return the shift of each median, divided by the largest allowed shift.

        Above 1 means drift. The result is empty until the window is full. The median
        ignores a few unusual images, such as single defective parts.
        """
        with self._lock:
            medians = {
                name: statistics.median(values)
                for name, values in self._recent.items()
                if len(values) == self._window
            }
        return {
            name: abs(median / self._reference[name] - 1) / MAX_RELATIVE_SHIFT
            for name, median in medians.items()
        }
