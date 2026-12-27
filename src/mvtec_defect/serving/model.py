"""Load exported models and run them with ONNX Runtime."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from mvtec_defect.serving.images import image_statistics, resize, to_model_input

MODEL_FILE = "model.onnx"
METADATA_FILE = "metadata.json"


class ModelLoadError(RuntimeError):
    """Raised when a model folder is incomplete or damaged."""


@dataclass(frozen=True)
class Prediction:
    """Result for one image."""

    score: float
    is_defective: bool
    anomaly_map: np.ndarray
    statistics: dict[str, float]
    inference_seconds: float


def file_sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class DefectModel:
    """One exported PatchCore model for one product category."""

    def __init__(self, folder: Path, threads: int = 4) -> None:
        try:
            self.metadata: dict[str, Any] = json.loads(
                (folder / METADATA_FILE).read_text(encoding="utf-8")
            )
            if file_sha256(folder / MODEL_FILE) != self.metadata["sha256"]:
                msg = f"{folder / MODEL_FILE} does not match its checksum."
                raise ModelLoadError(msg)
            self.category: str = self.metadata["category"]
            self.version: str = self.metadata["version"]
            self.threshold = float(self.metadata["threshold"])
            height, width = self.metadata["input_size"]
            self.reference: dict[str, list[float]] = self.metadata[
                "reference_statistics"
            ]
        except (OSError, KeyError, ValueError) as err:
            msg = f"Cannot load the model in {folder}: {err!r}"
            raise ModelLoadError(msg) from err
        self.input_size = (int(height), int(width))

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(folder / MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, image: Image.Image) -> Prediction:
        """Score one image. A score at or above the threshold means defective."""
        pixels = resize(image, self.input_size)
        start = time.perf_counter()
        score, anomaly_map = self._session.run(
            ["pred_score", "anomaly_map"], {"input": to_model_input(pixels)}
        )
        seconds = time.perf_counter() - start
        value = float(np.asarray(score).reshape(-1)[0])
        return Prediction(
            score=value,
            is_defective=value >= self.threshold,
            anomaly_map=np.asarray(anomaly_map).reshape(self.input_size),
            statistics=image_statistics(pixels),
            inference_seconds=seconds,
        )


def load_models(root: Path, threads: int = 4) -> dict[str, DefectModel]:
    """Load every model folder below root.

    Raises:
        ModelLoadError: If there is no model or if one of them is damaged.
    """
    folders = sorted(path.parent for path in root.glob(f"*/{METADATA_FILE}"))
    if not folders:
        msg = f"No models found in {root}."
        raise ModelLoadError(msg)
    models = [DefectModel(folder, threads) for folder in folders]
    return {model.category: model for model in models}
