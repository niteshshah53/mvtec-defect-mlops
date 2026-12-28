"""Prometheus metrics of the service."""

from __future__ import annotations

from collections.abc import Iterator

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from mvtec_defect.serving.drift import DriftMonitor


class DriftCollector(Collector):
    """Compute the drift scores when Prometheus asks for them."""

    def __init__(self, monitors: dict[str, DriftMonitor]) -> None:
        self._monitors = monitors

    def collect(self) -> Iterator[GaugeMetricFamily]:
        """Return the current drift scores."""
        gauge = GaugeMetricFamily(
            "defect_drift_score",
            "Difference between recent images and training images. Above 1 is drift.",
            labels=["category", "statistic"],
        )
        for category, monitor in self._monitors.items():
            for statistic, value in monitor.scores().items():
                gauge.add_metric([category, statistic], value)
        yield gauge


class ServiceMetrics:
    """All metrics of one application, with their own registry."""

    def __init__(self, monitors: dict[str, DriftMonitor]) -> None:
        self.registry = CollectorRegistry()
        self.registry.register(DriftCollector(monitors))
        self.predictions = Counter(
            "defect_predictions_total",
            "Inspected images by result.",
            ["category", "result"],
            registry=self.registry,
        )
        self.rejected = Counter(
            "defect_rejected_requests_total",
            "Requests without a prediction, by reason.",
            ["reason"],
            registry=self.registry,
        )
        self.scores = Histogram(
            "defect_anomaly_score",
            "Anomaly scores. The decision threshold is 0.5.",
            ["category"],
            buckets=[i / 10 for i in range(1, 11)],
            registry=self.registry,
        )
        self.inference_seconds = Histogram(
            "defect_inference_seconds",
            "Time spent in the model.",
            ["category"],
            buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5],
            registry=self.registry,
        )
        for category in monitors:
            for result in ("good", "defective"):
                self.predictions.labels(category, result)
