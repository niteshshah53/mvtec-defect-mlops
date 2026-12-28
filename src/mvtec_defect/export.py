"""Export a trained PatchCore checkpoint to ONNX, with everything the service needs."""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mvtec_defect.serving.images import (
    image_statistics,
    load_image,
    resize,
    to_model_input,
)
from mvtec_defect.serving.model import (
    METADATA_FILE,
    MODEL_FILE,
    DefectModel,
    file_sha256,
)
from mvtec_defect.train import TrainConfig, load_params

logger = logging.getLogger(__name__)

# Anomalib normalizes scores so that the threshold from the validation images is 0.5.
THRESHOLD = 0.5
OPSET = 18
MAX_SCORE_DIFFERENCE = 0.01


class ExportError(RuntimeError):
    """Raised when the exported model does not behave like the original."""


def find_checkpoint(root: Path) -> Path:
    """Return the only checkpoint below root."""
    # Anomalib adds a link named "latest" that points to the newest run.
    checkpoints = [
        path for path in sorted(root.rglob("model.ckpt")) if "latest" not in path.parts
    ]
    if len(checkpoints) != 1:
        msg = f"Expected exactly one model.ckpt below {root}, found {len(checkpoints)}."
        raise ExportError(msg)
    return checkpoints[0]


def split_paths(config: TrainConfig) -> dict[str, list[str]]:
    """Return the image paths of each split, relative to the dataset folder."""
    from anomalib.data import MVTecAD
    from anomalib.data.utils.split import TestSplitMode, ValSplitMode

    datamodule = MVTecAD(
        root=config.data_root,
        category=config.category,
        seed=config.seed,
        test_split_mode=TestSplitMode(config.test_split_mode),
        val_split_mode=ValSplitMode(config.val_split_mode),
        val_split_ratio=config.val_split_ratio,
    )
    datamodule.setup()
    root = config.data_root.resolve()
    datasets = {
        "train": datamodule.train_data,
        "validation": datamodule.val_data,
        "test": datamodule.test_data,
    }
    return {
        name: sorted(
            Path(path).resolve().relative_to(root).as_posix()
            for path in dataset.samples.image_path
        )
        for name, dataset in datasets.items()
    }


def export_onnx(checkpoint: Path, path: Path, size: tuple[int, int]) -> Any:
    """Write the ONNX file and return the PyTorch model on the CPU."""
    import torch
    from anomalib.models import Patchcore

    class ScoreAndMap(torch.nn.Module):
        """Return only the two outputs that the service uses."""

        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            result = self.model(image)
            return result.pred_score, result.anomaly_map

    # The checkpoint was written by train.py on this machine, so it can be trusted.
    # Never use weights_only=False for a file from somebody else: it can run code.
    model = Patchcore.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False
    )
    module = ScoreAndMap(model).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module,
            (torch.zeros(1, 3, *size),),
            str(path),
            input_names=["input"],
            output_names=["pred_score", "anomaly_map"],
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            verbose=False,
        )
    return module


def reference_statistics(
    images: list[Path], size: tuple[int, int]
) -> dict[str, list[float]]:
    """Return the statistics of the training images, one value per image."""
    result: dict[str, list[float]] = {}
    for path in images:
        statistics = image_statistics(resize(load_image(str(path)), size))
        for name, value in statistics.items():
            result.setdefault(name, []).append(round(value, 3))
    return result


def largest_score_difference(
    module: Any, model: DefectModel, images: list[Path]
) -> float:
    """Compare PyTorch and ONNX Runtime on real images."""
    import torch

    differences = []
    for path in images:
        image = load_image(str(path))
        batch = torch.from_numpy(to_model_input(resize(image, model.input_size)))
        with torch.no_grad():
            expected = float(module(batch)[0])
        differences.append(abs(expected - model.predict(image).score))
    return max(differences)


def export_model(
    config: TrainConfig, artifacts: Path, output_dir: Path, splits_file: Path
) -> dict[str, Any]:
    """Export one category and return its metadata.

    Raises:
        ExportError: If the ONNX model returns different scores than PyTorch.
    """
    splits = split_paths(config)
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    splits_file.write_text(
        json.dumps(splits, indent=1) + "\n", encoding="utf-8", newline="\n"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILE
    module = export_onnx(find_checkpoint(artifacts), model_path, config.image_size)

    checksum = file_sha256(model_path)
    metadata = {
        "category": config.category,
        "version": checksum[:12],
        "sha256": checksum,
        "threshold": THRESHOLD,
        "input_size": list(config.image_size),
        "training": {
            "backbone": config.backbone,
            "coreset_sampling_ratio": config.coreset_sampling_ratio,
            "seed": config.seed,
            "train_images": len(splits["train"]),
        },
        "reference_statistics": reference_statistics(
            [config.data_root / name for name in splits["train"]], config.image_size
        ),
    }
    (output_dir / METADATA_FILE).write_text(
        json.dumps(metadata) + "\n", encoding="utf-8", newline="\n"
    )

    # Use validation images here, so that the test images stay untouched.
    samples = [config.data_root / name for name in splits["validation"]]
    difference = largest_score_difference(module, DefectModel(output_dir), samples)
    logger.info("Largest score difference PyTorch / ONNX: %.6f", difference)
    if not np.isfinite(difference) or difference > MAX_SCORE_DIFFERENCE:
        msg = f"ONNX and PyTorch scores differ by {difference:.4f}."
        raise ExportError(msg)
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Run the export from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--category", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits-file", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_params(args.params, category_override=args.category)
    metadata = export_model(config, args.artifacts, args.output_dir, args.splits_file)
    print(f"Exported {metadata['category']}, version {metadata['version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
