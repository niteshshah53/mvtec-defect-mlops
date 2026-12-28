"""Add a tested model to the MLflow model registry and mark it as the current one."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from mvtec_defect.evaluate import gate_failures
from mvtec_defect.serving.model import METADATA_FILE

ALIAS = "champion"


class RegistrationError(RuntimeError):
    """Raised when a model must not be registered."""


def check_release(metadata: dict, metrics: dict, gate: dict[str, float]) -> None:
    """Make sure that this exact model was evaluated and passed the quality gate."""
    if metrics["model_version"] != metadata["version"]:
        msg = (
            f"The metrics belong to version {metrics['model_version']}, "
            f"not to {metadata['version']}. Evaluate the model first."
        )
        raise RegistrationError(msg)
    if failures := gate_failures(metrics, gate):
        raise RegistrationError("; ".join(failures))


def register(model_dir: Path, metrics: dict, params: dict) -> str:
    """Register one exported model and return its version in the registry."""
    import mlflow

    metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    check_release(metadata, metrics, params["quality_gate"])

    mlflow.set_tracking_uri(params["mlflow_tracking_uri"])
    mlflow.set_experiment(params["mlflow_experiment_name"])
    client = mlflow.MlflowClient()
    name = f"defect-{metadata['category']}"
    if not client.search_registered_models(f"name = '{name}'"):
        client.create_registered_model(name)
    for known in client.search_model_versions(f"name = '{name}'"):
        if known.tags.get("sha256") == metadata["sha256"]:
            client.set_registered_model_alias(name, ALIAS, known.version)
            return known.version

    with mlflow.start_run(run_name=f"release_{metadata['category']}") as run:
        mlflow.log_params(metadata["training"])
        mlflow.log_metrics(
            {key: value for key, value in metrics.items() if key != "model_version"}
        )
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        source = mlflow.get_artifact_uri("model")
    version = client.create_model_version(
        name, source, run.info.run_id, tags={"sha256": metadata["sha256"]}
    ).version
    client.set_registered_model_alias(name, ALIAS, version)
    return version


def main(argv: list[str] | None = None) -> int:
    """Register all exported models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--metrics", type=Path, default=Path("metrics/service"))
    args = parser.parse_args(argv)

    params = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    for metadata_file in sorted(args.models.glob(f"*/{METADATA_FILE}")):
        folder = metadata_file.parent
        metrics = json.loads(
            (args.metrics / f"{folder.name}.json").read_text(encoding="utf-8")
        )
        version = register(folder, metrics, params)
        print(f"defect-{folder.name}: version {version} is now '{ALIAS}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
