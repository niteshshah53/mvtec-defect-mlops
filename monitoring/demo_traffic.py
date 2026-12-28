"""Simulate a production line: first normal light, then a lamp that gets weaker.

Start the service with docker compose, run this script and watch the dashboard.
"""

from __future__ import annotations

import argparse
import io
import os
import random
import time
from pathlib import Path

import httpx2
from PIL import Image, ImageEnhance


def main() -> None:
    """Send images with a small share of defects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--seconds", type=float, default=120, help="per phase")
    parser.add_argument("--defects", type=float, default=0.05, help="share of defects")
    args = parser.parse_args()

    test = args.data_root / args.category / "test"
    good = sorted(test.glob("good/*.png"))
    defective = sorted(set(test.glob("*/*.png")) - set(good))
    key = os.environ.get("DEFECT_API_KEY", "")
    headers = {"X-API-Key": key} if key else {}
    chance = random.Random(0)

    with httpx2.Client(base_url=args.url, headers=headers, timeout=30) as client:
        for phase, brightness in (("normal light", 1.0), ("weak lamp", 0.7)):
            print(phase, flush=True)
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                source = defective if chance.random() < args.defects else good
                image = Image.open(chance.choice(source)).convert("RGB")
                buffer = io.BytesIO()
                ImageEnhance.Brightness(image).enhance(brightness).save(buffer, "JPEG")
                response = client.post(
                    f"/v1/inspect/{args.category}",
                    files={"file": ("part.jpg", buffer.getvalue())},
                )
                response.raise_for_status()
                time.sleep(0.1)


if __name__ == "__main__":
    main()
