"""Small shared MLflow configuration and artifact logging helpers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping


def configure_mlflow():
    """Load .env and configure MLflow/S3 settings. Returns imported mlflow module."""
    from dotenv import load_dotenv
    load_dotenv(override=False)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        raise RuntimeError(
            "Set MLFLOW_TRACKING_URI in .env (copy .env.example and edit it) before logging."
        )

    # boto3/MLflow use these standard AWS variables for S3-compatible artifact stores.
    endpoint = os.getenv("MLFLOW_S3_ENDPOINT_URL", "").strip()
    if endpoint:
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = endpoint

    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "product-category-classification"))
    return mlflow


def log_params_safely(mlflow, params: Mapping[str, Any]) -> None:
    """Log scalar params, stringifying values unsupported by MLflow's parameter API."""
    clean = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    mlflow.log_params(clean)


def log_artifacts(mlflow, artifacts: Mapping[str, str | Path]) -> None:
    """Upload local files to MLflow under stable artifact subdirectories."""
    for artifact_path, local_path in artifacts.items():
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Cannot log missing artifact: {path}")
        mlflow.log_artifact(str(path), artifact_path=artifact_path or None)
