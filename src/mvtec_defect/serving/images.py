"""Image decoding, preprocessing and simple image statistics."""

from __future__ import annotations

import io
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = ("PNG", "JPEG", "BMP")
MAX_PIXELS = 40_000_000

# Pillow warns above this size and raises an error above twice this size. The explicit
# check in load_image is stricter and runs before any pixel is decoded.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InvalidImageError(ValueError):
    """Raised when the input is not an image that the service can process."""


def load_image(source: bytes | BinaryIO | str) -> Image.Image:
    """Decode an image as RGB.

    Args:
        source: Encoded image as bytes, an open file or a file path.

    Raises:
        InvalidImageError: If the data is no supported image or is too large.
    """
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        image = Image.open(stream, formats=ALLOWED_FORMATS)
        if image.width * image.height > MAX_PIXELS:
            msg = f"The image has more than {MAX_PIXELS} pixels."
            raise InvalidImageError(msg)
        return image.convert("RGB")
    except InvalidImageError:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ) as err:
        msg = "The file is not a valid PNG, JPEG or BMP image."
        raise InvalidImageError(msg) from err


def resize(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Resize to (height, width) and return an RGB array of type uint8.

    Pillow smooths the image while making it smaller, like the transform used during
    training. The resize inside the exported model does not, so the service must resize
    the image before it calls the model.
    """
    height, width = size
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))


def to_model_input(pixels: np.ndarray) -> np.ndarray:
    """Convert an RGB array (H, W, 3) to a float batch (1, 3, H, W) in [0, 1]."""
    return (pixels.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]


def image_statistics(pixels: np.ndarray) -> dict[str, float]:
    """Describe an image with three numbers that react to camera or light problems."""
    gray = pixels.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4 * gray[1:-1, 1:-1]
    )
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(np.abs(laplacian).mean()),
    }


def heatmap_overlay(image: Image.Image, anomaly_map: np.ndarray) -> bytes:
    """Draw the anomaly map in red over the image and return a PNG."""
    # 0.5 is the decision threshold, so areas far below it stay clear.
    strength = np.clip((anomaly_map - 0.3) / 0.7, 0.0, 1.0)
    mask = Image.fromarray((strength * 200).astype(np.uint8)).resize(
        image.size, Image.Resampling.BILINEAR
    )
    overlay = Image.composite(Image.new("RGB", image.size, (255, 0, 0)), image, mask)
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    return buffer.getvalue()
