"""Detect when new images look different from the training images.

A model cannot notice by itself that a lamp is broken or a lens is dirty. It only
returns wrong scores. So the service compares simple image statistics of the most
recent images with those of the training images.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np

# Factor for a two-sided significance level of 0.001.
KS_FACTOR = math.sqrt(-0.5 * math.log(0.001 / 2))


def ks_statistic(sample: Sequence[float], reference: Sequence[float]) -> float:
    """Return the two-sample Kolmogorov-Smirnov statistic.

    It is the largest distance between the two cumulative distributions: 0 for equal
    samples and 1 for samples without overlap.
    """
    a = np.sort(np.asarray(sample, dtype=float))
    b = np.sort(np.asarray(reference, dtype=float))
    values = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.abs(cdf_a - cdf_b).max())


def ks_threshold(sample_size: int, reference_size: int) -> float:
    """Return the value above which a difference is unlikely to be chance."""
    return KS_FACTOR * math.sqrt(
        (sample_size + reference_size) / (sample_size * reference_size)
    )


class DriftMonitor:
    """Compare a sliding window of image statistics with the training images."""

    def __init__(
        self, reference: Mapping[str, Sequence[float]], window: int = 50
    ) -> None:
        self._reference = {name: list(values) for name, values in reference.items()}
        self._recent = {name: deque(maxlen=window) for name in self._reference}
        self._window = window
        self._lock = threading.Lock()

    def add(self, statistics: Mapping[str, float]) -> None:
        """Add the statistics of one image."""
        with self._lock:
            for name, recent in self._recent.items():
                recent.append(statistics[name])

    def scores(self) -> dict[str, float]:
        """Return one value per statistic. Above 1 means drift.

        The result is empty until the window is full.
        """
        with self._lock:
            recent = {name: list(values) for name, values in self._recent.items()}
        return {
            name: ks_statistic(values, self._reference[name])
            / ks_threshold(len(values), len(self._reference[name]))
            for name, values in recent.items()
            if len(values) == self._window
        }
