"""Modelling code: features, time split, candidate models, metrics, training with MLflow."""

import os

# Must be set before mlflow is first imported, hence here.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
