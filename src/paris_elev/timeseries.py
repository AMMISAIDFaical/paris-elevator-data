"""Turn stored raw versions into a clean equipment x time panel.

Pipeline (used by the EDA and modelling notebooks):

    raw = load_snapshots(store)      # one row per equipment per stored version
    clean = destale(raw)             # drop records older than one already seen
    hourly = to_hourly(clean)        # regular hourly grid, state carried forward
    events = status_events(hourly)   # failure / repair transitions

Why de-staling: the open-data API sometimes serves an *older* record for an
equipment (its ``timestamp`` goes backwards), so the status appears to flip back
and forth. A record is stale when its ``timestamp`` is older than the newest one
already seen for that equipment; it is replaced by that newest record.
"""

from __future__ import annotations

import pandas as pd

from paris_elev.storage.versioned_store import VersionedStore

DOWN = "En panne"
UP = "En fonctionnement"
MONITORED = "Télé-surveillé"

KEEP_COLS = ["identifiant", "type_equipement", "arrondissement", "adresse",
             "equipement", "coordonnees_geograhiques", "statut", "timestamp"]


def load_snapshots(store: VersionedStore, monitored_only: bool = True) -> pd.DataFrame:
    """All live versions stacked, with ``snapshot_utc`` = when that state was first seen.

    A version seen several times (unchanged pulls) also appears at its
    ``last_seen_utc`` so the panel knows the state was still valid then.
    """
    frames = []
    for v in store.versions():
        df = pd.read_csv(store.path_of(v), sep=";", encoding="utf-8-sig", dtype=str)
        df = df[KEEP_COLS + ["equipement_telesurveille"]]
        seen = {v["first_seen_utc"], v["last_seen_utc"]}
        for t in seen:
            frames.append(df.assign(snapshot_utc=pd.Timestamp(t), version=v["version"]))
    raw = pd.concat(frames, ignore_index=True)

    if monitored_only:
        raw = raw[raw["equipement_telesurveille"] == MONITORED]
    raw = raw.drop(columns="equipement_telesurveille")
    raw = raw.drop_duplicates(["identifiant", "snapshot_utc"], keep="first")

    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    raw["arrondissement"] = pd.to_numeric(raw["arrondissement"], errors="coerce").astype("Int64")
    raw["is_down"] = (raw["statut"] == DOWN).astype(int)
    return raw.sort_values(["identifiant", "snapshot_utc"]).reset_index(drop=True)


def destale(raw: pd.DataFrame) -> pd.DataFrame:
    """Replace records older than the newest already seen (per equipment).

    Adds ``stale`` (bool) so the amount of cleaning stays visible.
    """
    df = raw.sort_values(["identifiant", "snapshot_utc"]).copy()
    newest = df.groupby("identifiant")["timestamp"].cummax()
    df["stale"] = df["timestamp"].notna() & (df["timestamp"] < newest)
    for col in ["statut", "timestamp", "is_down"]:
        df[col] = df[col].mask(df["stale"])
        df[col] = df.groupby("identifiant")[col].ffill()
    df["is_down"] = df["is_down"].astype(int)
    return df.reset_index(drop=True)


def to_hourly(clean: pd.DataFrame) -> pd.DataFrame:
    """Regular hourly panel: last known state in each hour, carried forward over gaps.

    ``observed`` is False for hours with no pull (state carried forward).
    """
    df = clean.assign(hour=clean["snapshot_utc"].dt.floor("h"))
    df = df.sort_values("snapshot_utc").groupby(["identifiant", "hour"]).last().reset_index()
    hours = pd.date_range(df["hour"].min(), df["hour"].max(), freq="h")
    static = ["type_equipement", "arrondissement", "adresse", "equipement",
              "coordonnees_geograhiques"]
    out = []
    for eq, g in df.groupby("identifiant"):
        g = g.set_index("hour").reindex(hours)
        g["observed"] = g["snapshot_utc"].notna()
        g = g.ffill()
        g["identifiant"] = eq
        out.append(g.dropna(subset=["statut"]))  # before the first sighting: unknown
    panel = pd.concat(out).rename_axis("hour").reset_index()
    panel["is_down"] = panel["is_down"].astype(int)
    panel["stale"] = panel["stale"].astype(bool)
    return panel[["hour", "identifiant", "statut", "is_down", "timestamp", "observed", "stale",
                  *static]]


def status_events(hourly: pd.DataFrame) -> pd.DataFrame:
    """Status transitions in the hourly panel: 'failure' (up -> down) and 'repair'."""
    df = hourly.sort_values(["identifiant", "hour"])
    prev = df.groupby("identifiant")["is_down"].shift()
    ev = df[prev.notna() & (df["is_down"] != prev)].copy()
    ev["event"] = ev["is_down"].map({1: "failure", 0: "repair"})
    return ev[["hour", "identifiant", "event", "type_equipement", "arrondissement", "timestamp"]]


def outages(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per down spell: start, end, duration in hours, and whether it is censored.

    ``left_censored``: already down at the first hour of the panel (started earlier).
    ``right_censored``: still down at the last hour.
    """
    first, last = hourly["hour"].min(), hourly["hour"].max()
    rows = []
    for eq, g in hourly.sort_values("hour").groupby("identifiant"):
        spell = (g["is_down"] != g["is_down"].shift()).cumsum()
        for _, s in g[g["is_down"] == 1].groupby(spell[g["is_down"] == 1]):
            start, end = s["hour"].iloc[0], s["hour"].iloc[-1] + pd.Timedelta(hours=1)
            rows.append({
                "identifiant": eq,
                "type_equipement": s["type_equipement"].iloc[0],
                "start": start, "end": end,
                "hours": (end - start) / pd.Timedelta(hours=1),
                "left_censored": start == first,
                "right_censored": s["hour"].iloc[-1] == last,
                "down_since_ts": s["timestamp"].iloc[0],
            })
    return pd.DataFrame(rows)
