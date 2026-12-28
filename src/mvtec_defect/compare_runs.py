"""Summarize repeated training runs as a Markdown table."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NAME = re.compile(r"(?P<backbone>.+)_ratio_(?P<ratio>[\d.]+?)(_seed_\d+)?$")


def summarize_runs(root: Path) -> str:
    """Return mean, lowest and highest value for each repeated configuration."""
    groups: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    for path in sorted(root.glob("*/*.json")):
        match = NAME.match(path.stem)
        if match:
            key = (path.parent.name, match["backbone"], match["ratio"])
            groups.setdefault(key, []).append(json.loads(path.read_text("utf-8")))

    lines = [
        "| Category | Backbone | Coreset ratio | Runs | Image AUROC | Pixel AUROC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (category, backbone, ratio), runs in groups.items():
        cells = []
        for name in ("image_AUROC", "pixel_AUROC"):
            values = [run[name] for run in runs]
            mean = sum(values) / len(values)
            cells.append(f"{mean:.3f} ({min(values):.3f} to {max(values):.3f})")
        lines.append(
            f"| {category} | {backbone} | {ratio} | {len(runs)} | {' | '.join(cells)} |"
        )
    return "\n".join(lines)


def main() -> int:
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-root", type=Path, default=Path("metrics/experiments/day3")
    )
    print(summarize_runs(parser.parse_args().metrics_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
