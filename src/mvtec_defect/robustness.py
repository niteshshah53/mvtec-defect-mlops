"""Test what happens when the camera or the light changes.

Each test image is changed in the same way, for example made darker. The report shows
how many mistakes the model makes then, and whether the drift monitor notices it.

Drift is measured on good parts only, because nearly all parts on a real line are good.
In the test images, about three of four parts are defective.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import yaml
from PIL import Image, ImageEnhance, ImageFilter

from mvtec_defect.evaluate import evaluate, is_defective
from mvtec_defect.serving.drift import DriftMonitor
from mvtec_defect.serving.images import image_statistics, load_image, resize
from mvtec_defect.serving.model import DefectModel

CHANGES: dict[str, Callable[[Image.Image], Image.Image]] = {
    "unchanged": lambda image: image,
    "10% darker": lambda image: ImageEnhance.Brightness(image).enhance(0.9),
    "30% darker": lambda image: ImageEnhance.Brightness(image).enhance(0.7),
    "30% brighter": lambda image: ImageEnhance.Brightness(image).enhance(1.3),
    "out of focus": lambda image: image.filter(
        ImageFilter.GaussianBlur(image.width / 200)
    ),
}


def measure_changes(
    model: DefectModel, data_root: Path, splits: dict[str, list[str]]
) -> dict:
    """Return mistakes on the test images and drift scores for every change."""
    good_parts = [
        data_root / name
        for name in splits["validation"] + splits["test"]
        if not is_defective(name)
    ]
    report = {}
    for label, change in CHANGES.items():
        metrics, _ = evaluate(model, data_root, splits["test"], change)
        monitor = DriftMonitor(model.reference, window=len(good_parts))
        for path in good_parts:
            pixels = resize(change(load_image(str(path))), model.input_size)
            monitor.add(image_statistics(pixels))
        drift = {name: round(value, 2) for name, value in monitor.scores().items()}
        report[label] = {
            "missed_defects": metrics["missed_defects"],
            "false_alarms": metrics["false_alarms"],
            "drift": drift,
            "drift_detected": max(drift.values()) > 1,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    """Write the robustness report of one model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--splits-file", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)

    params = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    splits = json.loads(args.splits_file.read_text(encoding="utf-8"))
    report = measure_changes(DefectModel(args.model), Path(params["data_root"]), splits)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
