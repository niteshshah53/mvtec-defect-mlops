"""Evaluate an exported model on the test images and apply the quality gate.

This runs the same code as the inference service, so the numbers describe what a user
of the service gets, not only what the training framework reports.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from mvtec_defect.serving.images import load_image
from mvtec_defect.serving.model import DefectModel


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the probability that a defective image scores higher than a good one."""
    values = np.asarray(scores, dtype=float)
    defective = np.asarray(labels, dtype=bool)
    if defective.all() or not defective.any():
        msg = "AUROC needs good and defective images."
        raise ValueError(msg)
    difference = values[defective][:, None] - values[~defective][None, :]
    return float((difference > 0).mean() + 0.5 * (difference == 0).mean())


def is_defective(name: str) -> bool:
    """Read the label from a dataset path such as bottle/test/good/001.png."""
    return Path(name).parent.name != "good"


def summarize(
    scores: Sequence[float], labels: Sequence[bool], threshold: float
) -> dict:
    """Count the two kinds of mistakes and compute the metrics."""
    predicted = np.asarray(scores) >= threshold
    actual = np.asarray(labels, dtype=bool)
    missed = int((~predicted & actual).sum())
    false_alarms = int((predicted & ~actual).sum())
    found = int((predicted & actual).sum())
    return {
        "image_AUROC": round(auroc(scores, labels), 4),
        "image_F1Score": round(2 * found / (2 * found + missed + false_alarms), 4),
        "defective_images": int(actual.sum()),
        "missed_defects": missed,
        "good_images": int((~actual).sum()),
        "false_alarms": false_alarms,
    }


def evaluate(
    model: DefectModel,
    data_root: Path,
    names: Sequence[str],
    change: Callable[[Image.Image], Image.Image] | None = None,
) -> tuple[dict, list[dict[str, float]]]:
    """Score images and return the metrics and the image statistics.

    Args:
        model: Exported model.
        data_root: Dataset folder.
        names: Image paths relative to data_root.
        change: Optional function that changes each image first.
    """
    scores, statistics = [], []
    for name in names:
        image = load_image(str(data_root / name))
        result = model.predict(change(image) if change else image)
        scores.append(result.score)
        statistics.append(result.statistics)
    labels = [is_defective(name) for name in names]
    return summarize(scores, labels, model.threshold), statistics


def gate_failures(metrics: dict[str, Any], gate: dict[str, float]) -> list[str]:
    """Return the reasons why a model must not be released. Empty means it may."""
    failures = []
    if metrics["image_AUROC"] < gate["min_image_auroc"]:
        failures.append(
            f"image AUROC {metrics['image_AUROC']} is below {gate['min_image_auroc']}"
        )
    missed = metrics["missed_defects"] / metrics["defective_images"]
    if missed > gate["max_missed_defects"]:
        failures.append(
            f"{missed:.1%} of the defects were missed, "
            f"allowed are {gate['max_missed_defects']:.1%}"
        )
    return failures


def main(argv: list[str] | None = None) -> int:
    """Evaluate one model. The exit code is 1 if the quality gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--splits-file", type=Path, required=True)
    parser.add_argument("--metrics-file", type=Path, required=True)
    args = parser.parse_args(argv)

    params = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    names = json.loads(args.splits_file.read_text(encoding="utf-8"))["test"]
    model = DefectModel(args.model)
    metrics, _ = evaluate(model, Path(params["data_root"]), names)
    metrics["model_version"] = model.version

    args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_file.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(metrics, indent=2))

    failures = gate_failures(metrics, params["quality_gate"])
    for failure in failures:
        print(f"QUALITY GATE FAILED: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
