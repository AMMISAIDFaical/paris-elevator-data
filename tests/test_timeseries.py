import pandas as pd

from paris_elev.timeseries import destale, outages, status_events, to_hourly


def _raw(rows):
    df = pd.DataFrame(rows, columns=["identifiant", "snapshot_utc", "statut", "timestamp"])
    df["snapshot_utc"] = pd.to_datetime(df["snapshot_utc"], utc=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["is_down"] = (df["statut"] == "En panne").astype(int)
    for c in ["type_equipement", "adresse", "equipement", "coordonnees_geograhiques"]:
        df[c] = "x"
    df["arrondissement"] = 1
    return df


def test_destale_replaces_older_records():
    raw = _raw([
        ("A", "2026-01-01 10:00", "En fonctionnement", "2026-01-01 05:00"),
        ("A", "2026-01-01 11:00", "En panne", "2026-01-01 10:30"),
        ("A", "2026-01-01 12:00", "En fonctionnement", "2026-01-01 05:00"),  # stale flip-back
        ("A", "2026-01-01 13:00", "En fonctionnement", "2026-01-01 12:45"),  # real repair
    ])
    clean = destale(raw)
    assert clean["stale"].tolist() == [False, False, True, False]
    assert clean["is_down"].tolist() == [0, 1, 1, 0]


def test_hourly_events_and_outages():
    raw = _raw([
        ("A", "2026-01-01 10:10", "En fonctionnement", "2026-01-01 05:00"),
        ("A", "2026-01-01 12:20", "En panne", "2026-01-01 12:00"),   # gap at 11h -> carried
        ("A", "2026-01-01 14:05", "En fonctionnement", "2026-01-01 14:00"),
    ])
    hourly = to_hourly(destale(raw))
    assert len(hourly) == 5 and hourly["observed"].sum() == 3
    assert hourly["is_down"].tolist() == [0, 0, 1, 1, 0]
    assert status_events(hourly)["event"].tolist() == ["failure", "repair"]
    out = outages(hourly)
    assert out["hours"].tolist() == [2.0]
    assert not out["left_censored"].any() and not out["right_censored"].any()
