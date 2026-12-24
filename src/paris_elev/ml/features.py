"""Features and targets from the hourly panel (see paris_elev.timeseries).

Every feature at hour t uses information available at t only. Targets look
into the future and are NaN when that future is not observed yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from paris_elev import timeseries as ts
from paris_elev.ml.tasks import ONSET, STATUS

FEATURES = [
    "is_down",
    "hours_in_state",
    "hours_since_report",
    "hour_of_day",
    "is_street",
    "arrondissement",
    "past_failures",
    "past_down_share",
]


def load_hourly_panel(store) -> pd.DataFrame:
    """De-staled hourly panel restricted to equipment with a working/down status."""
    hourly = ts.to_hourly(ts.destale(ts.load_snapshots(store)))
    return hourly[hourly["statut"].isin([ts.UP, ts.DOWN])].reset_index(drop=True)


def add_features(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.sort_values(["identifiant", "hour"]).reset_index(drop=True)
    g = df.groupby("identifiant")["is_down"]

    spell = (df["is_down"] != g.shift()).groupby(df["identifiant"]).cumsum()
    df["hours_in_state"] = df.groupby([df["identifiant"], spell]).cumcount() + 1
    df["hours_since_report"] = ((df["hour"] - df["timestamp"]).dt.total_seconds() / 3600).clip(lower=0)
    df["hour_of_day"] = df["hour"].dt.hour
    df["is_street"] = (df["type_equipement"] == "Ascenseur voie publique").astype(int)
    df["arrondissement"] = df["arrondissement"].astype(float)
    failure = (df["is_down"] == 1) & (g.shift() == 0)
    df["past_failures"] = failure.astype(int).groupby(df["identifiant"]).cumsum()
    df["past_down_share"] = g.transform(lambda s: s.expanding().mean())
    df[FEATURES] = df[FEATURES].astype(float)
    return df


def add_targets(df: pd.DataFrame, status_horizon: int = STATUS.horizon,
                onset_window: int = ONSET.horizon) -> pd.DataFrame:
    df = df.sort_values(["identifiant", "hour"]).copy()
    g = df.groupby("identifiant")["is_down"]
    # status in `status_horizon` hours
    df[STATUS.target] = g.shift(-status_horizon)
    # any down hour in (t, t + onset_window]; defined only for working equipment
    future = pd.concat([g.shift(-k) for k in range(1, onset_window + 1)], axis=1)
    df[ONSET.target] = future.max(axis=1).where(future.notna().all(axis=1))
    df.loc[df["is_down"] == 1, ONSET.target] = np.nan
    return df


def build_dataset(hourly: pd.DataFrame) -> pd.DataFrame:
    return add_targets(add_features(hourly))


def latest_rows(hourly: pd.DataFrame) -> pd.DataFrame:
    """Features of every equipment at the most recent hour: the rows to predict on."""
    df = add_features(hourly)
    return df[df["hour"] == df["hour"].max()].reset_index(drop=True)
