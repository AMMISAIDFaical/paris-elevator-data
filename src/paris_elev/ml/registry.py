"""MLflow setup and model-registry helpers shared by training and the API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from paris_elev import config
from paris_elev.ml.tasks import Task


def setup(tracking_uri: str | None = None, artifact_dir: Path | None = None,
          experiment: str = config.MLFLOW_EXPERIMENT) -> str:
    """Point MLflow at the tracking store and make sure the experiment exists."""
    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        artifacts = Path(artifact_dir or config.MLFLOW_ARTIFACT_DIR).resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(experiment, artifact_location=artifacts.as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def champion_uri(task: Task) -> str:
    return f"models:/{task.registered_model}@{config.CHAMPION_ALIAS}"


def champion_info(task: Task) -> dict[str, Any] | None:
    """Registry metadata of the task's champion, or None if there is none yet."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(task.registered_model, config.CHAMPION_ALIAS)
    except MlflowException:
        return None
    run = client.get_run(mv.run_id) if mv.run_id else None
    return {
        "task": task.name,
        "description": task.description,
        "registered_model": task.registered_model,
        "version": int(mv.version),
        "alias": config.CHAMPION_ALIAS,
        "model": mv.tags.get("model_name"),
        "run_id": mv.run_id,
        "data_version": mv.tags.get("data_version"),
        "metrics": dict(run.data.metrics) if run else {},
    }


def load_champion(task: Task):
    """The champion as a scikit-learn estimator (has predict_proba)."""
    return mlflow.sklearn.load_model(champion_uri(task))
