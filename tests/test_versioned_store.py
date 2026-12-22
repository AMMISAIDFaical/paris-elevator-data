import gzip
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from paris_elev.storage.versioned_store import RetentionPolicy, VersionedStore, content_hash

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)


def _csv(tmp_path, body, name="x.csv"):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


def test_hash_ignores_row_order_and_bom(tmp_path):
    a = _csv(tmp_path, "\ufeffh;k\n1;2\n3;4\n", "a.csv")
    b = _csv(tmp_path, "h;k\r\n3;4\r\n1;2\r\n", "b.csv")
    assert content_hash(a) == content_hash(b)


def test_stored_file_is_readable_gzip(tmp_path):
    store = VersionedStore(tmp_path / "raw", "ds")
    entry, _ = store.add(_csv(tmp_path, "\ufeffh;k\n1;2\n"), NOW)
    path = store.path_of(entry)
    assert gzip.decompress(path.read_bytes()).decode("utf-8-sig") == "h;k\n1;2\n"
    assert pd.read_csv(path, sep=";", encoding="utf-8-sig").shape == (1, 2)


def _fill(store, tmp_path, times):
    for i, t in enumerate(times):
        store.add(_csv(tmp_path, f"h\n{i}\n"), t)


def test_retention_policy(tmp_path):
    store = VersionedStore(tmp_path / "raw", "ds")
    times = (
        [NOW - timedelta(days=2, hours=h) for h in (3, 2, 1)]          # recent: keep all 3
        + [NOW - timedelta(days=40, hours=h) for h in (3, 2, 1)]       # daily zone: keep 1
        + [NOW - timedelta(days=400 + d) for d in (5, 4, 3)]           # monthly zone
    )
    _fill(store, tmp_path, sorted(times))
    policy = RetentionPolicy(keep_all_days=30, keep_daily_days=365)

    planned = store.prune(policy, apply=False, now=NOW)
    assert len(store.versions()) == 9  # dry run deletes nothing

    store.prune(policy, apply=True, now=NOW)
    kept = store.versions()
    assert len(kept) == 3 + 1 + len({t.strftime("%Y-%m") for t in times[6:]})
    assert len(store.versions(include_pruned=True)) == 9  # history kept in manifest
    for v in planned:
        assert not (store.root / v["path"]).exists()
        with pytest.raises(FileNotFoundError):
            store.path_of(v["version"])


def test_size_cap_keeps_latest(tmp_path):
    store = VersionedStore(tmp_path / "raw", "ds")
    _fill(store, tmp_path, [NOW - timedelta(hours=h) for h in (3, 2, 1)])
    store.prune(RetentionPolicy(max_total_mb=1e-9), apply=True, now=NOW)
    assert [v["version"] for v in store.versions()] == ["20261222T110000Z"]
