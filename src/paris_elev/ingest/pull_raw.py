"""Pull the dataset and store it as a new raw version (CSV, gzipped) under data/raw/.

    data/raw/<dataset_id>/manifest.jsonl                         # version catalog
    data/raw/<dataset_id>/YYYY/MM/DD/<dataset_id>_<version>.csv.gz

A pull identical to the latest version creates no file. After each pull the retention
policy from config.py is applied (disable with --no-prune).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from paris_elev import config
from paris_elev.ingest import opendata_paris
from paris_elev.storage.versioned_store import RetentionPolicy, VersionedStore

log = logging.getLogger("paris_elev.pull_raw")


class LowDiskSpaceError(RuntimeError):
    pass


def default_policy() -> RetentionPolicy:
    return RetentionPolicy(
        keep_all_days=config.RETENTION_KEEP_ALL_DAYS,
        keep_daily_days=config.RETENTION_KEEP_DAILY_DAYS,
        max_total_mb=config.RETENTION_MAX_TOTAL_MB,
    )


def check_free_space(path: Path, min_free_mb: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(path).free / 1024 / 1024
    if free_mb < min_free_mb:
        raise LowDiskSpaceError(
            f"Only {free_mb:.0f} MB free on disk (< {min_free_mb:.0f} MB): pull aborted")


def pull(dataset_id: str, raw_dir: Path, *, delimiter: str = ";", where: str | None = None,
         prune: bool = True, policy: RetentionPolicy | None = None,
         ) -> tuple[dict, bool]:
    """Download one snapshot into the versioned store. Returns (version_entry, created)."""
    check_free_space(raw_dir, config.MIN_FREE_DISK_MB)
    store = VersionedStore(raw_dir, dataset_id)
    now = datetime.now(UTC)

    try:
        source_meta = opendata_paris.fetch_metadata(dataset_id).get("metas", {}).get("default", {})
    except (OSError, RuntimeError, ValueError) as exc:  # nice-to-have only
        log.warning("Could not fetch dataset metadata: %s", exc)
        source_meta = {}

    with tempfile.TemporaryDirectory(dir=raw_dir) as tmpdir:
        tmp_csv = Path(tmpdir) / "download.csv"
        log.info("Downloading %s", dataset_id)
        opendata_paris.download_csv(tmp_csv, dataset_id, delimiter=delimiter, where=where)
        entry, created = store.add(tmp_csv, now, extra={
            "source_url": opendata_paris.dataset_url(dataset_id) + "/exports/csv",
            "where": where,
            "delimiter": delimiter,
            "source_modified": source_meta.get("modified"),
            "source_data_processed": source_meta.get("data_processed"),
        })

    if prune:
        store.prune(policy or default_policy(), apply=True)
    return entry, created


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=config.DATASET_ID, help="Opendatasoft dataset id")
    parser.add_argument("--out", type=Path, default=config.RAW_DIR, help="raw data directory")
    parser.add_argument("--delimiter", default=";", help="CSV delimiter (default ';')")
    parser.add_argument("--where", default=None,
                        help="optional ODSQL filter, e.g. \"arrondissement=3\"")
    parser.add_argument("--no-prune", action="store_true", help="skip the retention policy")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    entry, created = pull(args.dataset, args.out, delimiter=args.delimiter, where=args.where,
                          prune=not args.no_prune)
    store = VersionedStore(args.out, args.dataset)
    print(f"{'new' if created else 'unchanged'} version {entry['version']}: "
          f"{store.path_of(entry)}")


if __name__ == "__main__":
    main()
