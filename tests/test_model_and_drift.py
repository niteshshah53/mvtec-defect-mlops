"""Tests for model loading, drift detection, evaluation and the quality gate."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from mvtec_defect import evaluate, robustness
from mvtec_defect.evaluate import auroc, gate_failures, is_defective, summarize
from mvtec_defect.export import find_checkpoint, reference_statistics
from mvtec_defect.register import RegistrationError, check_release
from mvtec_defect.serving.drift import DriftMonitor
from mvtec_defect.serving.model import DefectModel, ModelLoadError, load_models


def test_damaged_model_file_is_rejected(models_dir: Path, tmp_path: Path) -> None:
    folder = tmp_path / "bottle"
    shutil.copytree(models_dir / "bottle", folder)
    with (folder / "model.onnx").open("ab") as file:
        file.write(b"x")

    with pytest.raises(ModelLoadError, match="checksum"):
        DefectModel(folder)


def test_missing_models_are_reported(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="No models"):
        load_models(tmp_path)


def test_incomplete_metadata_is_reported(tmp_path: Path) -> None:
    (tmp_path / "bottle").mkdir()
    (tmp_path / "bottle" / "metadata.json").write_text("{}")

    with pytest.raises(ModelLoadError):
        load_models(tmp_path)


@pytest.mark.parametrize(("value", "score"), [(100, 0), (115, 1), (85, 1), (130, 2)])
def test_drift_score_is_the_shift_of_the_median(value: float, score: float) -> None:
    monitor = DriftMonitor({"brightness": [90, 100, 110]}, window=3)
    for _ in range(3):
        monitor.add({"brightness": value})

    assert monitor.scores() == {"brightness": pytest.approx(score)}


def test_few_unusual_images_are_no_drift() -> None:
    monitor = DriftMonitor({"brightness": [100]}, window=20)
    for i in range(20):
        monitor.add({"brightness": 250 if i % 5 == 0 else 100})

    assert monitor.scores()["brightness"] == 0


def test_drift_monitor_waits_for_a_full_window_and_forgets_old_images() -> None:
    monitor = DriftMonitor({"brightness": [100]}, window=20)
    for _ in range(19):
        monitor.add({"brightness": 200})
    assert monitor.scores() == {}

    monitor.add({"brightness": 200})
    assert monitor.scores()["brightness"] > 1

    for _ in range(20):
        monitor.add({"brightness": 100})
    assert monitor.scores()["brightness"] == 0


def test_auroc_counts_ties_as_half() -> None:
    assert auroc([0.1, 0.9], [False, True]) == 1
    assert auroc([0.9, 0.1], [False, True]) == 0
    assert auroc([0.5, 0.5], [False, True]) == 0.5
    with pytest.raises(ValueError, match="good and defective"):
        auroc([0.5], [True])


def test_summary_counts_both_kinds_of_mistakes() -> None:
    result = summarize([0.9, 0.4, 0.6, 0.1], [True, True, False, False], 0.5)

    assert result["missed_defects"] == 1
    assert result["false_alarms"] == 1
    assert result["image_F1Score"] == 0.5


def test_label_comes_from_the_folder_name() -> None:
    assert not is_defective("bottle/test/good/001.png")
    assert is_defective("bottle/test/broken_large/001.png")


@pytest.mark.parametrize(
    ("area", "missed", "failures"), [(0.99, 1, 0), (0.90, 1, 1), (0.90, 20, 2)]
)
def test_quality_gate(area: float, missed: int, failures: int) -> None:
    metrics = {"image_AUROC": area, "missed_defects": missed, "defective_images": 100}
    gate = {"min_image_auroc": 0.95, "max_missed_defects": 0.1}

    assert len(gate_failures(metrics, gate)) == failures


def test_telemetry_of_the_runtime_is_switched_off() -> None:
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"


def test_evaluate_command_applies_the_gate(models_dir: Path, tmp_path: Path) -> None:
    names = []
    for folder, gray in (("good", 10), ("scratch", 240), ("scratch", 100)):
        name = f"bottle/test/{folder}/{gray}.png"
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (50, 50), (gray,) * 3).save(tmp_path / name)
        names.append(name)
    (tmp_path / "splits.json").write_text(json.dumps({"validation": [], "test": names}))
    (tmp_path / "params.yaml").write_text(
        f"data_root: {tmp_path.as_posix()}\n"
        "quality_gate: {min_image_auroc: 0.9, max_missed_defects: 0.1}\n"
    )
    arguments = [
        *("--params", str(tmp_path / "params.yaml")),
        *("--model", str(models_dir / "bottle")),
        *("--splits-file", str(tmp_path / "splits.json")),
    ]

    # One of two defects is missed (score 0.39), so the gate must fail.
    metrics_file = tmp_path / "metrics.json"
    assert evaluate.main([*arguments, "--metrics-file", str(metrics_file)]) == 1
    assert json.loads(metrics_file.read_text())["missed_defects"] == 1

    report_file = tmp_path / "report.json"
    assert robustness.main([*arguments, "--report", str(report_file)]) == 0
    assert set(json.loads(report_file.read_text())) == set(robustness.CHANGES)


def test_only_the_evaluated_model_can_be_registered() -> None:
    gate = {"min_image_auroc": 0.95, "max_missed_defects": 0.1}
    good = {
        "model_version": "abc",
        "image_AUROC": 0.99,
        "missed_defects": 0,
        "defective_images": 10,
    }

    check_release({"version": "abc"}, good, gate)
    with pytest.raises(RegistrationError, match="Evaluate the model first"):
        check_release({"version": "new"}, good, gate)
    with pytest.raises(RegistrationError, match="below"):
        check_release({"version": "abc"}, good | {"image_AUROC": 0.5}, gate)


def test_reference_has_one_value_per_training_image(tmp_path: Path) -> None:
    paths = [tmp_path / f"{gray}.png" for gray in (10, 20, 30)]
    for path in paths:
        Image.new("RGB", (40, 40), (int(path.stem),) * 3).save(path)

    result = reference_statistics(paths, (32, 32))

    assert result["brightness"] == [10, 20, 30]
    assert len(result["contrast"]) == len(result["sharpness"]) == 3


def test_export_ignores_the_link_to_the_latest_run(tmp_path: Path) -> None:
    for run in ("v0", "latest"):
        (tmp_path / run).mkdir()
        (tmp_path / run / "model.ckpt").touch()

    assert find_checkpoint(tmp_path) == tmp_path / "v0" / "model.ckpt"
