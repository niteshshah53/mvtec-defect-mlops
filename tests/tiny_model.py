"""Create a tiny ONNX model with the same inputs and outputs as the real ones.

It reports the brightness of the image as the anomaly score, so a black image is good
and a white image is defective. CI uses it to test the service, the container and the
Kubernetes deployment without the dataset or trained weights.

Usage: python -m tests.tiny_model <models folder>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from mvtec_defect.serving.images import image_statistics
from mvtec_defect.serving.model import METADATA_FILE, MODEL_FILE, file_sha256

SIZE = 256


def write_tiny_model(folder: Path, category: str) -> None:
    """Write model.onnx and metadata.json."""
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input", "axes"], ["score_4d"]),
            helper.make_node("Reshape", ["score_4d", "shape"], ["pred_score"]),
            helper.make_node("ReduceMean", ["input", "channel"], ["anomaly_map"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [
            helper.make_tensor_value_info("pred_score", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info(
                "anomaly_map", TensorProto.FLOAT, [1, 1, SIZE, SIZE]
            ),
        ],
        [
            numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
            numpy_helper.from_array(np.array([1], np.int64), "channel"),
            numpy_helper.from_array(np.array([1], np.int64), "shape"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    onnx.checker.check_model(model)
    folder.mkdir(parents=True, exist_ok=True)
    onnx.save(model, folder / MODEL_FILE)

    # "Training images": dark gray with a little noise.
    random = np.random.default_rng(0)
    statistics = [
        image_statistics(
            random.normal(50 + i % 10, 5, (SIZE, SIZE, 3)).clip(0, 255).astype(np.uint8)
        )
        for i in range(100)
    ]
    checksum = file_sha256(folder / MODEL_FILE)
    metadata = {
        "category": category,
        "version": checksum[:12],
        "sha256": checksum,
        "threshold": 0.5,
        "input_size": [SIZE, SIZE],
        "training": {"backbone": "tiny", "train_images": len(statistics)},
        "reference_statistics": {
            name: [item[name] for item in statistics] for name in statistics[0]
        },
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")


if __name__ == "__main__":
    for name in ("bottle", "screw", "capsule"):
        write_tiny_model(Path(sys.argv[1]) / name, name)
