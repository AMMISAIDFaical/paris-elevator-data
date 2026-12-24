import numpy as np
import pandas as pd
import pytest

from paris_elev import timeseries as ts


@pytest.fixture(scope="session")
def hourly():
    """Synthetic hourly panel: 12 equipment, 10 days, random failures and repairs."""
    rng = np.random.default_rng(0)
    hours = pd.date_range("2026-01-01", periods=240, freq="h", tz="UTC")
    frames = []
    for i in range(12):
        state, states = 0, []
        for _ in hours:
            state = int(rng.random() < 0.02) if state == 0 else int(rng.random() > 0.1)
            states.append(state)
        frames.append(pd.DataFrame({
            "hour": hours, "identifiant": f"E{i}", "is_down": states,
            "timestamp": hours - pd.Timedelta(hours=2),
            "type_equipement": "ERP" if i % 2 else "Ascenseur voie publique",
            "arrondissement": i + 1, "adresse": f"{i} rue X"}))
    df = pd.concat(frames, ignore_index=True)
    df["statut"] = df["is_down"].map({1: ts.DOWN, 0: ts.UP})
    return df


@pytest.fixture(scope="session")
def trained(hourly, tmp_path_factory):
    """Both tasks trained in a throwaway MLflow store. Returns (uri, results)."""
    from paris_elev.ml import registry
    from paris_elev.ml.features import build_dataset
    from paris_elev.ml.tasks import TASKS
    from paris_elev.ml.train import train_task

    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    registry.setup(uri, root / "artifacts")
    dataset = build_dataset(hourly)
    return uri, {n: train_task(t, dataset, "test-data") for n, t in TASKS.items()}
