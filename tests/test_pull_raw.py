from paris_elev.ingest import pull_raw
from paris_elev.storage.versioned_store import VersionedStore

CSV_V1 = "\ufeffa;b\n1;2\n3;4\n"
CSV_V2 = "\ufeffa;b\n1;2\n3;5\n"


def _fake_download(content):
    def fake(dest, dataset_id, *, delimiter, where):
        dest.write_text(content, encoding="utf-8")
        return dest.stat().st_size
    return fake


def test_pull_dedups_and_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_raw.opendata_paris, "fetch_metadata",
                        lambda _id: {"metas": {"default": {"modified": "2026-12-22"}}})
    monkeypatch.setattr(pull_raw.config, "MIN_FREE_DISK_MB", 0)

    monkeypatch.setattr(pull_raw.opendata_paris, "download_csv", _fake_download(CSV_V1))
    v1, created1 = pull_raw.pull("ds", tmp_path)
    _, created2 = pull_raw.pull("ds", tmp_path)          # identical -> no new version
    monkeypatch.setattr(pull_raw.opendata_paris, "download_csv", _fake_download(CSV_V2))
    v3, created3 = pull_raw.pull("ds", tmp_path)

    assert (created1, created2, created3) == (True, False, True)
    store = VersionedStore(tmp_path, "ds")
    versions = store.versions()
    assert len(versions) == 2
    assert versions[0]["times_seen"] == 2 and versions[0]["rows"] == 2
    assert versions[1]["parent"] == v1["version"]
    assert versions[0]["source_modified"] == "2026-12-22"
    assert store.path_of(v3).suffixes == [".csv", ".gz"]


def test_low_disk_space_aborts(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_raw.config, "MIN_FREE_DISK_MB", 1e12)
    try:
        pull_raw.pull("ds", tmp_path)
    except pull_raw.LowDiskSpaceError:
        return
    raise AssertionError("expected LowDiskSpaceError")
