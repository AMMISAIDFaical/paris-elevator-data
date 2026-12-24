import math

import mlflow
import pandas as pd
import pytest

from paris_elev.ml import registry
from paris_elev.ml.evaluate import evaluate, selection_key
from paris_elev.ml.features import FEATURES, add_features, build_dataset
from paris_elev.ml.models import ColumnClassifier
from paris_elev.ml.split import time_split
from paris_elev.ml.tasks import ONSET, STATUS, TASKS
from paris_elev.ml.train import NotEnoughDataError, train_task


def test_features_do_not_use_the_future(hourly):
    cut = hourly["hour"].min() + pd.Timedelta(hours=100)
    full = add_features(hourly)
    past = add_features(hourly[hourly["hour"] <= cut])
    pd.testing.assert_frame_equal(
        full[full["hour"] <= cut][FEATURES].reset_index(drop=True), past[FEATURES])


def test_targets_match_the_future(hourly):
    one = build_dataset(hourly[hourly["identifiant"] == "E0"])
    down = one["is_down"].to_numpy()
    for i in range(len(one) - ONSET.horizon):
        assert one[STATUS.target].iloc[i] == down[i + STATUS.horizon]
        if down[i] == 0:
            assert one[ONSET.target].iloc[i] == down[i + 1:i + 1 + ONSET.horizon].max()
        else:
            assert math.isnan(one[ONSET.target].iloc[i])
    assert one[STATUS.target].tail(STATUS.horizon).isna().all()


def test_split_embargo(hourly):
    train, test = time_split(build_dataset(hourly), ONSET.target, ONSET.horizon)
    assert train["hour"].max() + pd.Timedelta(hours=ONSET.horizon) < test["hour"].min()


def test_baseline_scores():
    X = pd.DataFrame({"is_down": [0, 1], "past_failures": [0, 3]})
    assert ColumnClassifier("is_down").fit(X).predict(X).tolist() == [0, 1]
    heuristic = ColumnClassifier("past_failures", squash=True).fit(X)
    assert heuristic.predict_proba(X)[:, 1].tolist() == [0, 0.75]


def test_metrics_and_selection():
    m = evaluate([0, 1, 1, 0], [0, 1, 0, 0], [0.1, 0.9, 0.4, 0.2], current_state=[0, 0, 0, 0])
    assert m["change_accuracy"] == 0.5 and m["n_changes"] == 2
    one_class = evaluate([0, 0], [0, 0], [0.1, 0.2])
    assert math.isnan(one_class["pr_auc"])
    assert selection_key(one_class, ("pr_auc",)) < selection_key(m, ("pr_auc",))


def test_training_tracks_runs_and_registers_the_best(trained):
    uri, results = trained
    registry.setup(uri)
    for name, task in TASKS.items():
        info = registry.champion_info(task)
        assert info["model"] == results[name].best_model
        runs = mlflow.search_runs(search_all_experiments=True,
                                  filter_string=f"tags.task = '{name}'")
        children = runs[runs["tags.model_name"].notna()]
        assert len(children) == 3
        metric = task.primary_metrics[0]
        assert info["metrics"][metric] == pytest.approx(children[f"metrics.{metric}"].max())


def test_every_candidate_can_be_reloaded(trained, hourly):
    """Whichever model wins later, the API must be able to load it."""
    uri, _ = trained
    registry.setup(uri)
    X = add_features(hourly)[FEATURES].head(5)
    models = mlflow.search_logged_models(output_format="list")
    assert len(models) == 6
    for m in models:
        assert mlflow.sklearn.load_model(m.model_uri).predict_proba(X).shape == (5, 2)


def test_training_refuses_single_class(hourly):
    never_down = build_dataset(hourly.assign(is_down=0))
    with pytest.raises(NotEnoughDataError):
        train_task(STATUS, never_down, "test-data")
