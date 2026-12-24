"""Time-based train/test split with an embargo."""

from __future__ import annotations

import numpy as np
import pandas as pd


def time_split(df: pd.DataFrame, target: str, horizon: int, test_share: float = 0.4
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test = the last `test_share` of the hours whose target is known.

    Training rows whose target window (t, t + horizon] reaches the test period are
    dropped (embargo), otherwise their labels would leak test-period information.
    """
    d = df.dropna(subset=[target])
    hours = np.sort(d["hour"].unique())
    if len(hours) < 2:
        raise ValueError(f"Not enough labelled hours for {target!r}: {len(hours)}")
    cutoff = hours[int(len(hours) * (1 - test_share))]
    train = d[d["hour"] + pd.Timedelta(hours=horizon) < cutoff]
    test = d[d["hour"] >= cutoff]
    return train, test
