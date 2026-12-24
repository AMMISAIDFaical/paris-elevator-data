"""Model and data access for the API (no HTTP here)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from paris_elev import config
from paris_elev.ml import registry
from paris_elev.ml.features import FEATURES, latest_rows, load_hourly_panel
from paris_elev.ml.tasks import Task
from paris_elev.storage.versioned_store import VersionedStore


class NotReadyError(RuntimeError):
    """No champion model or no data yet."""


class InvalidInputError(ValueError):
    """The request body does not match the expected features."""


class PredictionService:
    def __init__(self, store: VersionedStore | None = None, tracking_uri: str | None = None):
        registry.setup(tracking_uri)
        self.store = store or VersionedStore(config.RAW_DIR, config.DATASET_ID)
        self._models: dict[str, tuple[int, Any]] = {}
        self._latest: tuple[str, pd.DataFrame] | None = None

    def champion(self, task: Task) -> tuple[Any, dict[str, Any]]:
        """Champion model + metadata; reloaded only when the alias moves to a new version."""
        info = registry.champion_info(task)
        if info is None:
            raise NotReadyError(f"No champion for task '{task.name}': run paris-elev-train")
        cached = self._models.get(task.name)
        if cached is None or cached[0] != info["version"]:
            cached = (info["version"], registry.load_champion(task))
            self._models[task.name] = cached
        return cached[1], info

    def _latest_features(self) -> pd.DataFrame:
        version = self.store.latest()
        if version is None:
            raise NotReadyError("No data stored: run paris-elev-pull or git pull")
        # last_seen_utc also moves when an unchanged pull extends the panel
        key = f"{version['version']}|{version['last_seen_utc']}"
        if self._latest is None or self._latest[0] != key:
            self._latest = (key, latest_rows(load_hourly_panel(self.store)))
        return self._latest[1]

    @staticmethod
    def _score(model, X: pd.DataFrame) -> list[dict[str, Any]]:
        scores, labels = model.predict_proba(X)[:, 1], model.predict(X)
        return [{"score": round(float(s), 4), "prediction": int(y)}
                for s, y in zip(scores, labels, strict=True)]

    def predict(self, task: Task, instances: Any) -> dict[str, Any]:
        X = parse_instances(instances)
        model, info = self.champion(task)
        return {"model": _model_ref(info), "predictions": self._score(model, X)}

    def predict_latest(self, task: Task, identifiant: str | None = None) -> dict[str, Any]:
        model, info = self.champion(task)
        rows = self._latest_features()
        as_of = rows["hour"].iloc[0].isoformat()
        if task.only_working:
            rows = rows[rows["is_down"] == 0]
        if identifiant is not None:
            rows = rows[rows["identifiant"] == identifiant]
        out = []
        if len(rows):
            for row, pred in zip(rows.itertuples(), self._score(model, rows[FEATURES]),
                                 strict=True):
                out.append({"identifiant": row.identifiant, "adresse": row.adresse,
                            "is_down_now": bool(row.is_down), **pred})
        out.sort(key=lambda r: r["score"], reverse=True)
        return {"model": _model_ref(info), "as_of": as_of, "horizon_h": task.horizon,
                "count": len(out), "predictions": out}


def _model_ref(info: dict[str, Any]) -> dict[str, Any]:
    return {k: info[k] for k in ("registered_model", "version", "model")}


def parse_instances(instances: Any, max_rows: int = 1000) -> pd.DataFrame:
    """Validate `instances` (list of {feature: number}) into a feature DataFrame."""
    if not isinstance(instances, list) or not instances:
        raise InvalidInputError("'instances' must be a non-empty list of objects")
    if len(instances) > max_rows:
        raise InvalidInputError(f"At most {max_rows} instances per request")
    for i, row in enumerate(instances):
        if not isinstance(row, dict):
            raise InvalidInputError(f"instances[{i}] must be an object")
        missing = [f for f in FEATURES if f not in row]
        if missing:
            raise InvalidInputError(f"instances[{i}] is missing: {', '.join(missing)}")
        for f in FEATURES:
            v = row[f]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise InvalidInputError(f"instances[{i}].{f} must be a finite number")
    return pd.DataFrame(instances)[FEATURES].astype(float)
