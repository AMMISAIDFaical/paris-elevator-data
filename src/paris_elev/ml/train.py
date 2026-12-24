"""Train, evaluate and register models for each task, tracked in MLflow.

    paris-elev-train                 # all tasks
    paris-elev-train --task status   # one task

For each task: one parent run, one nested run per candidate (params, metrics,
model). The best candidate (task.primary_metrics, baselines win ties) is
registered as a new version of the task's registered model and gets the
`champion` alias, which is what the API serves.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from paris_elev import config
from paris_elev.ml import registry
from paris_elev.ml.evaluate import evaluate, selection_key
from paris_elev.ml.features import FEATURES, build_dataset, load_hourly_panel
from paris_elev.ml.models import candidates
from paris_elev.ml.split import time_split
from paris_elev.ml.tasks import TASKS, Task
from paris_elev.storage.versioned_store import VersionedStore

log = logging.getLogger("paris_elev.train")

PIP_REQUIREMENTS = [f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}",
                    f"numpy=={np.__version__}"]


# MLflow stores sklearn models with skops, which only loads types it trusts (safer than
# pickle). TreePredictor (gradient boosting) is flagged because a tampered file could crash
# the process: only load models from a registry you control.
TRUSTED_TYPES = [
    "paris_elev.ml.models.ColumnClassifier",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


class NotEnoughDataError(RuntimeError):
    pass


@dataclass
class TrainResult:
    task: str
    best_model: str
    metrics: dict[str, float]
    registered_model: str
    version: int
    run_id: str


def _simple_params(model) -> dict[str, str]:
    """Estimator params that are plain values (nested estimators are skipped)."""
    return {k: str(v) for k, v in model.get_params().items()
            if isinstance(v, (int, float, str, bool, type(None)))}


def train_task(task: Task, dataset: pd.DataFrame, data_version: str,
               test_share: float = 0.4, seed: int = 0) -> TrainResult:
    train, test = time_split(dataset, task.target, task.horizon, test_share)
    y_tr, y_te = train[task.target].astype(int), test[task.target].astype(int)
    if y_tr.nunique() < 2 or y_te.nunique() < 2:
        raise NotEnoughDataError(
            f"{task.name}: need both classes in train and test "
            f"(train positives={int(y_tr.sum())}, test positives={int(y_te.sum())})")
    X_tr, X_te = train[FEATURES], test[FEATURES]
    current = None if task.only_working else test["is_down"]

    with mlflow.start_run(run_name=f"{task.name}-{data_version}") as parent:
        mlflow.set_tags({"task": task.name, "data_version": data_version})
        mlflow.log_params({
            "task": task.name, "target": task.target, "horizon_h": task.horizon,
            "test_share": test_share, "seed": seed, "features": ",".join(FEATURES),
            "train_from": str(train["hour"].min()), "train_to": str(train["hour"].max()),
            "test_from": str(test["hour"].min()), "test_to": str(test["hour"].max()),
            "n_train": len(train), "n_test": len(test),
        })

        results: dict[str, tuple[dict[str, float], str, str]] = {}
        for name, model in candidates(task, seed).items():
            with mlflow.start_run(run_name=name, nested=True) as child:
                model.fit(X_tr, y_tr)
                score = model.predict_proba(X_te)[:, 1]
                metrics = evaluate(y_te, model.predict(X_te), score, current)
                mlflow.set_tags({"task": task.name, "model_name": name})
                mlflow.log_params({"model": name, **_simple_params(model)})
                mlflow.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
                info = mlflow.sklearn.log_model(
                    model, name="model",
                    signature=infer_signature(X_te, score),
                    input_example=X_te.head(3),
                    pip_requirements=PIP_REQUIREMENTS,
                    skops_trusted_types=TRUSTED_TYPES,
                )
                results[name] = (metrics, info.model_uri, child.info.run_id)
                log.info("%s / %s: %s", task.name, name,
                         {k: round(metrics[k], 3) for k in task.primary_metrics})

        # max() keeps the first of equal keys -> baselines (listed first) win ties
        best = max(results, key=lambda n: selection_key(results[n][0], task.primary_metrics))
        best_metrics, best_uri, best_run = results[best]
        mlflow.set_tag("best_model", best)
        mlflow.log_metrics({f"best_{k}": v for k, v in best_metrics.items() if not math.isnan(v)})

    mv = mlflow.register_model(best_uri, task.registered_model, tags={
        "task": task.name, "model_name": best, "data_version": data_version,
        "parent_run_id": parent.info.run_id})
    client = MlflowClient()
    client.update_model_version(
        task.registered_model, mv.version,
        description=f"{task.description} Best of {list(results)} by {task.primary_metrics}.")
    client.set_registered_model_alias(task.registered_model, config.CHAMPION_ALIAS, mv.version)
    log.info("%s: registered %s v%s (%s) as @%s", task.name, task.registered_model,
             mv.version, best, config.CHAMPION_ALIAS)
    return TrainResult(task.name, best, best_metrics, task.registered_model,
                       int(mv.version), best_run)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--test-share", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tracking-uri", default=None,
                        help=f"default: {config.MLFLOW_TRACKING_URI}")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    registry.setup(args.tracking_uri)
    store = VersionedStore(config.RAW_DIR, config.DATASET_ID)
    latest = store.latest()
    if latest is None:
        raise SystemExit("No data: run paris-elev-pull first")
    dataset = build_dataset(load_hourly_panel(store))

    tasks = TASKS.values() if args.task == "all" else [TASKS[args.task]]
    for task in tasks:
        try:
            r = train_task(task, dataset, latest["version"], args.test_share, args.seed)
            print(f"[{r.task}] champion = {r.best_model} -> {r.registered_model} v{r.version}  "
                  + "  ".join(f"{k}={r.metrics.get(k, float('nan')):.3f}"
                              for k in task.primary_metrics))
        except NotEnoughDataError as exc:
            print(f"[{task.name}] skipped: {exc}")


if __name__ == "__main__":
    main()
