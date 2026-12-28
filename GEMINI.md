# mvtec-defect-mlops

Goal: anomaly-detection service for industrial defects (MVTec AD; categories: bottle, screw, capsule) with reproducible training, experiment tracking, serving and monitoring.

Stack:

- Training: Python 3.11, uv, PyTorch, Anomalib (PatchCore), MLflow (SQLite backend), DVC
- Serving: ONNX Runtime, FastAPI, Docker, Kubernetes (Kustomize), Prometheus, Grafana
- Edge program: C++20, OpenCV, CMake
- Quality: pytest, ruff, GitHub Actions

Layout:

- `src/mvtec_defect/`: pipeline, with the API in `serving/`
- `edge/`: C++ program
- `deploy/`, `monitoring/`: Kubernetes manifests, alert rules, dashboard
- `tests/`, `docs/`, `params.yaml`, `dvc.yaml`
- `data/`, `artifacts/`, `models/`: not in Git
- `metrics/`, `reports/`: results of the pipeline, in Git

Rules:

- small commits
- run ruff and pytest before finishing a task
- never invent metric values
- never commit data, mlruns, mlflow.db or weights
- show command output
- ask before adding dependencies
- log non-obvious decisions in `docs/decisions.md`
