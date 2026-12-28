# Architecture and Tooling Decisions

## 1. Project Scaffolding and Build Backend
- **Date**: 2026-10-04
- **Decision**: Use `hatchling` as the build backend with a standard `src/` layout (`src/mvtec_defect/`).
- **Rationale**: `hatchling` is the default and best-supported PEP 517/621 build backend for `uv`. It cleanly handles src-based packaging and editable installs.

## 2. Python Version Pinning
- **Date**: 2026-10-04
- **Decision**: Target Python 3.11 via `requires-python = ">=3.11,<3.12"` in `pyproject.toml` and `.python-version`.
- **Rationale**: Strict compatibility with Anomalib and PyTorch stacks specified in project requirements.

## 3. Dependency Management
- **Date**: 2026-10-04
- **Decision**: Manage development dependencies (`pytest`, `ruff`, `pre-commit`) via PEP 735 `[dependency-groups].dev`.
- **Rationale**: Keeps runtime dependencies decoupled from developer and CI tooling while integrating seamlessly with `uv sync`.

## 4. GitHub Actions CI Pipeline
- **Date**: 2026-10-04
- **Decision**: Use `astral-sh/setup-uv@v5` with caching enabled, `uv python install 3.11`, and `uv sync --locked` to run Ruff (lint + format check) and pytest on pushes to `main` and pull requests.
- **Rationale**: Keeps CI fast, deterministic, and isolated. Avoids installing heavy ML dependencies (Anomalib, PyTorch) or downloading dataset files in the PR/linting loop.

## 5. MVTec AD Dataset Validation and Summary Schema
- **Date**: 2026-10-04
- **Decision**: Implement dataset structure validation and counting via `summarize_dataset(root, categories)` using standard library modules only (`pathlib`, `json`, `argparse`). Validation errors raise `DatasetValidationError`, inheriting from both `ValueError` and `FileNotFoundError`. Validates folder structure (`train/good`, `test/good`, `test/<defect>`, `ground_truth/<defect>`) and image-to-mask count equality for every defect type. Returns a plain dictionary mapping category names to summary metrics (`train_good`, `test_good`, `test_defects`, `test_defects_total`, `test_total`, `ground_truth_masks`, `ground_truth_defects`).
- **Rationale**: Ensures reproducible and automated data validation across categories (bottle, screw, capsule) before training, while keeping CI and tests lightweight with zero heavy runtime dependencies.

## 6. Dataset Inspection Image Library
- **Date**: 2026-10-04
- **Decision**: Use the already-declared Pillow dependency for dataset contact-sheet generation.
- **Rationale**: Pillow provides the required image loading, resizing, compositing, labeling, and PNG output without adding matplotlib, numpy, or other dependencies.

## 7. Contact-Sheet Visual Inspection
- **Date**: 2026-10-04
- **Observation**: The inspected contact sheets showed substantial variation in defect size, location, and shape, including large regions, thin line-like defects, and multi-component masks. Several defects were subtle in raw images, especially some screw and capsule examples. Good samples also varied in screw orientation, capsule imprint/logo visibility, and bottle appearance/reflections.

## 8. Anomalib PatchCore Training and MLflow Tracking Pipeline
- **Date**: 2026-10-13
- **Decision**: Implement `src/mvtec_defect/train.py` using Anomalib 2.7.0 (`MVTecAD`, `Patchcore`, `Engine`), Lightning seeding (`seed_everything`), and MLflow (`sqlite:///mlflow.db`) experiment tracking.
- **Key Details**:
  1. Configuration: Loaded and validated from `params.yaml` with explicit settings for category, backbone, coreset sampling ratio, image size, and seed. The CLI `--category` argument allows overriding the active category while preserving other defaults.
  2. Pre-processing: Uses `Patchcore.configure_pre_processor(image_size=config.image_size)` to construct standard resize and normalization transformations.
  3. Dynamic Metric Extraction: Metric dictionaries returned by `Engine.test()` are dynamically extracted and serialized without hardcoded metric names or values, saved to `metrics/<category>.json`.
  4. MLflow Tracking: Tracks runs under experiment `mvtec_defect_patchcore` with SQLite backend `sqlite:///mlflow.db`. Logs hyperparameters, actual test metrics, the saved model checkpoint artifact, and the metrics file.
  5. Lazy ML Imports: Heavy ML imports (`anomalib`, `torch`, `lightning`, `mlflow`) are deferred to runtime inside `train_model()` so parameter validation, CLI parsing, and unit tests execute instantaneously in lightweight CI environments (`uv sync --locked`) without requiring heavy GPU/PyTorch packages.

## 9. Disjoint Validation and Test Evaluation Protocol
- **Date**: 2026-10-13
- **Decision**: Use the explicit protocol `test_split_mode=from_dir`, `val_split_mode=from_test`, and `val_split_ratio=0.5` with seed 42.
- **Rationale**: Anomalib derives score-normalization statistics and F1 decision thresholds from validation outputs, not from test outputs. The revised protocol makes validation and test image paths disjoint while retaining both image labels for the supported categories.
- **Limitation**: Validation samples are split from the official test directory, but the resulting validation and test subsets are disjoint. This changes the evaluated test subset and must be disclosed when comparing results with the frozen Week 1 baseline.

## 10. PatchCore Experiment Matrix Runner and Preflight Protection
- **Date**: 2026-10-14
- **Decision**: Implement `src/mvtec_defect/experiments.py` to coordinate the approved PatchCore experiment matrix across model backbones and coreset sampling ratios with preflight destination protection and strict run gating.
- **Key Details**:
  1. Approved 12-Run Matrix:
     - Categories: `bottle`, `screw`, `capsule` (3 industrial defect categories).
     - Backbones: `wide_resnet50_2`, `resnet50` (2 feature extractors).
     - Coreset Sampling Ratios: `0.01`, `0.1` (2 memory/speed trade-off ratios).
     - Full matrix comprises exactly 12 configurations (3 × 2 × 2).
     - Pilot Run: `bottle` with `wide_resnet50_2` and ratio `0.01` (`--pilot` CLI flag) to validate the pipeline before executing full matrices.
     - CLI Filter Validation: Explicitly validates `--category`, `--backbone`, and `--ratio` arguments against the approved domains, rejecting any values outside the approved sets with a nonzero exit code before any training occurs.
  2. Fixed Evaluation Settings:
     - Maintains strictly fixed evaluation settings across all 12 matrix runs: `test_split_mode=from_dir`, `val_split_mode=from_test`, `val_split_ratio=0.5`, `seed=42`, and `image_size=(256, 256)`.
     - Parameterizes category, backbone, and coreset ratio in memory via `build_experiment_specs()` without mutating `params.yaml`.
  3. Isolated Output Locations:
     - Artifacts are isolated under `artifacts/day3_experiments/<category>/<backbone>_ratio_<ratio>/`.
     - Metrics are isolated under `metrics/experiments/day3/<category>/<backbone>_ratio_<ratio>.json`.
     - Canonical ratio formatting (`format_ratio`) normalizes values (e.g. `0.1`, `0.01`) to avoid duplicate folders or path divergence.
     - Guarantees zero collision with baseline outputs (`artifacts/<category>`, `metrics/<category>.json`).
     - Output roots are resolved dynamically at call time (`artifacts_root: Path | None = None`, `metrics_root: Path | None = None`) to ensure test isolation and monkeypatch safety.
  4. Preflight Overwrite Protection:
     - Validates planned destinations before executing any model training or initialization (`run_preflight_checks()`).
     - Aborts immediately with `PreflightError` if any target artifact directory or metrics file already exists on disk, or if duplicate destination paths exist within the planned batch.
     - Prevents silent re-use of old outputs or accidental overwrites.
  5. Training Authorization Gate:
     - No training runs or DVC training stages begin until explicitly authorized by the user/team lead.
     - Dry-run capability (`--dry-run`) enables inspecting planned configurations, parameters, and destination paths safely without invoking GPU training or modifying disk state.


## 11. Repeated Runs Before Choosing a Configuration
- **Date**: 2026-12-28
- **Decision**: Repeat the WideResNet configurations with seeds 42, 43 and 44. The seed changes both the validation/test split and the coreset.
- **Rationale**: One run per configuration cannot show whether a difference of 0.01 AUROC is real. `python -m mvtec_defect.compare_runs` prints mean, lowest and highest value.

## 12. Coreset Ratio 0.01 for Deployment
- **Date**: 2026-12-28
- **Decision**: Deploy the model with 1% of the image patches in the memory bank instead of 10%.
- **Rationale**: On four CPU threads, one image takes about 70 ms instead of 200 to 280 ms, and the file has 113 to 120 MB instead of 231 to 301 MB. The mean image AUROC over three seeds is the same for bottle, 0.006 lower for capsule and 0.009 lower for screw.
- **Limitation**: The configurations were compared on test images, so the comparison is slightly optimistic. With enough computing power, 0.1 is the better choice for screw.

## 13. ONNX Export and Own Preprocessing
- **Date**: 2026-12-28
- **Decision**: Export with batch size 1 and opset 18. The service resizes the image itself. The export fails if a score differs by more than 0.01 from PyTorch on the validation images.
- **Rationale**: ONNX Runtime needs no PyTorch, so the environment shrinks from several gigabytes to less than 200 MB. Anomalib switches off antialiasing in the exported resize, which is different from training. With an input that already has the right size, that step does nothing.

## 14. Evaluation Through the Service Code
- **Date**: 2026-12-28
- **Decision**: `evaluate.py` uses the same classes as the API and applies a quality gate. `register.py` refuses models without a passed evaluation of exactly the same file.
- **Rationale**: The numbers describe what a user gets. They differ slightly from the metrics that Anomalib reports during training, because Pillow and Torchvision do not resize in exactly the same way.

## 15. Drift Detection With Image Statistics
- **Date**: 2026-12-28
- **Decision**: Compare the median brightness, contrast and sharpness of the last 50 images with the training images. A shift of more than 15% raises an alert.
- **Rationale**: There are no labels in production, so accuracy cannot be measured there. A broken lamp or a lens out of focus changes these values at once, and a person can understand the alert.
- **Rejected alternative**: A Kolmogorov-Smirnov test. It raised alerts for unchanged bottle and screw images, because it also finds very small differences. The screw test images, for example, are 7% darker than the training images. This is statistically significant, but does not matter in practice.
- **Limitation**: The limit of 15% was chosen after looking at the robustness results of these three categories. The monitor finds changes of the whole image, not a new kind of defect.

## 16. Telemetry of ONNX Runtime Switched Off
- **Date**: 2026-12-28
- **Observation**: ONNX Runtime 1.32 for Linux connects to a Microsoft server. In a test, the address was redirected to a local listener: three connections with the default setting, none with `ORT_DISABLE_TELEMETRY=1`.
- **Decision**: Set this variable in the Python package, both images and the C++ program.

## 17. C++ Program for Devices Without Python
- **Date**: 2026-12-28
- **Decision**: Provide a small command line program with ONNX Runtime and OpenCV. It resizes like Pillow, because `cv::resize` with bilinear interpolation skips pixels when it makes an image smaller.
- **Verification**: Same decision as the Python service for all 375 original test images of the three categories, largest score difference 0.005.

## 18. Kubernetes Deployment
- **Date**: 2026-12-28
- **Decision**: Plain manifests with Kustomize. The image contains the models, so one image is one exact release and a rollback also restores the model.
- **Verification**: `deploy/smoke-test.sh` replaces all pods while a client sends requests, and fails if a single request fails. CI runs it on a kind cluster.
- **Limitation**: Tested only on local and CI clusters, not in a cloud.

## 19. Old Week 1 Metrics Moved
- **Date**: 2026-12-28
- **Decision**: Remove `metrics/bottle.json`, `capsule.json` and `screw.json`. Identical copies stay in `baselines/week1/`.
- **Rationale**: They come from the old protocol, where the threshold was chosen on the test images (section 9). They must not be confused with the current results in `metrics/service/`.
