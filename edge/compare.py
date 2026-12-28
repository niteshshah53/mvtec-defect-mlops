"""Check that the C++ program and the Python service return the same decisions.

First run defect-inspect and save its output, then pass the file with --results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mvtec_defect.serving.images import load_image
from mvtec_defect.serving.model import DefectModel

MAX_DIFFERENCE = 0.01


def make_images(folder: Path) -> None:
    """Write random images with different sizes and brightness."""
    folder.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(0)
    sizes = ((900, 900), (1024, 700), (333, 517), (100, 80))
    for i, (height, width) in enumerate(sizes * 3):
        low = 18 * i
        pixels = random.integers(low, low + 50, (height, width, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"{i:02}.png")


def main() -> int:
    """Create test images or compare results. The exit code is 1 for a difference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--make-images", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--image-root", type=Path, default=Path())
    args = parser.parse_args()
    if args.make_images:
        make_images(args.make_images)
        return 0

    model = DefectModel(args.models / args.category)
    differences, changed = [], 0
    for line in args.results.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result = model.predict(load_image(str(args.image_root / row["image"])))
        differences.append(abs(result.score - row["score"]))
        changed += result.is_defective != row["is_defective"]
    print(
        f"{len(differences)} images, largest score difference {max(differences):.4f}, "
        f"{changed} different decisions"
    )
    return 1 if changed or max(differences) > MAX_DIFFERENCE else 0


if __name__ == "__main__":
    raise SystemExit(main())
