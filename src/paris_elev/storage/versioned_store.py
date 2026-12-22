"""Versioned, deduplicated, compressed storage for raw CSV snapshots.

Layout of one dataset::

    <raw_dir>/<dataset_id>/
        manifest.jsonl                                    # one JSON line per version
        YYYY/MM/DD/<dataset_id>_<version_id>.csv.gz       # the raw export, gzipped as-is

A *version* is a distinct state of the dataset. A pull whose content is identical to the
latest version does not create a file: it only moves that version's ``last_seen_utc``.
So each version is valid from ``first_seen_utc`` to (at least) ``last_seen_utc``.

Pruned versions stay in the manifest with ``"pruned": true`` (their file is deleted),
so the full version history and content hashes remain auditable.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MANIFEST = "manifest.jsonl"


def content_hash(path: Path) -> str:
    """SHA-256 of the CSV content, insensitive to row order, BOM and line endings."""
    text = path.read_bytes().decode("utf-8-sig")
    lines = text.splitlines()
    header, rows = (lines[0], sorted(lines[1:])) if lines else ("", [])
    h = hashlib.sha256()
    for line in [header, *rows]:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class RetentionPolicy:
    keep_all_days: int = 30
    keep_daily_days: int = 365
    max_total_mb: float = 0  # 0 = no cap


class VersionedStore:
    def __init__(self, raw_dir: Path, dataset_id: str):
        self.dataset_id = dataset_id
        self.root = Path(raw_dir) / dataset_id
        self.manifest_path = self.root / MANIFEST

    # ---------------------------------------------------------------- manifest
    def _read(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        with self.manifest_path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _write(self, entries: Iterable[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for e in entries:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        os.replace(tmp, self.manifest_path)  # atomic

    def versions(self, include_pruned: bool = False) -> list[dict[str, Any]]:
        """All versions, oldest first."""
        return [v for v in self._read() if include_pruned or not v.get("pruned")]

    def latest(self) -> dict[str, Any] | None:
        vs = self.versions()
        return vs[-1] if vs else None

    def get(self, version_id: str) -> dict[str, Any]:
        for v in self._read():
            if v["version"] == version_id:
                return v
        raise KeyError(f"No version {version_id!r} in {self.manifest_path}")

    def path_of(self, version: dict[str, Any] | str) -> Path:
        v = self.get(version) if isinstance(version, str) else version
        if v.get("pruned"):
            raise FileNotFoundError(f"Version {v['version']} was pruned")
        return self.root / v["path"]

    # ---------------------------------------------------------------- write
    def add(self, csv_path: Path, pulled_at: datetime, extra: dict[str, Any] | None = None,
            ) -> tuple[dict[str, Any], bool]:
        """Store `csv_path` as a new version unless identical to the latest one.

        Returns (version_entry, created). The source file is left untouched.
        """
        entries = self._read()
        digest = content_hash(csv_path)
        live = [e for e in entries if not e.get("pruned")]
        stamp = pulled_at.astimezone(UTC).isoformat(timespec="seconds")

        if live and live[-1]["sha256"] == digest:
            live[-1]["last_seen_utc"] = stamp
            live[-1]["times_seen"] = live[-1].get("times_seen", 1) + 1
            self._write(entries)
            log.info("Unchanged since version %s: no new file written", live[-1]["version"])
            return live[-1], False

        version_id = pulled_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        rel = Path(pulled_at.astimezone(UTC).strftime("%Y/%m/%d")) / f"{self.dataset_id}_{version_id}.csv.gz"
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".gz.part")
        with csv_path.open("rb") as src, gzip.open(tmp, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)
        os.replace(tmp, dest)

        with csv_path.open(encoding="utf-8-sig") as fh:
            rows = max(sum(1 for _ in fh) - 1, 0)

        entry = {
            "version": version_id,
            "sha256": digest,
            "path": rel.as_posix(),
            "first_seen_utc": stamp,
            "last_seen_utc": stamp,
            "times_seen": 1,
            "rows": rows,
            "bytes_raw": csv_path.stat().st_size,
            "bytes_stored": dest.stat().st_size,
            "parent": live[-1]["version"] if live else None,
            **(extra or {}),
        }
        entries.append(entry)
        self._write(entries)
        log.info("New version %s (%d rows, %d -> %d bytes)", version_id, rows,
                 entry["bytes_raw"], entry["bytes_stored"])
        return entry, True

    # ---------------------------------------------------------------- retention
    def plan_prune(self, policy: RetentionPolicy, now: datetime | None = None
                   ) -> list[dict[str, Any]]:
        """Return the versions the policy would delete (nothing is deleted here)."""
        now = now or datetime.now(UTC)
        live = self.versions()
        if len(live) <= 1:
            return []

        def ts(v: dict[str, Any]) -> datetime:
            return datetime.fromisoformat(v["first_seen_utc"])

        keep: set[str] = {live[-1]["version"]}  # always keep the latest
        last_of_bucket: dict[str, str] = {}
        for v in live:  # oldest -> newest, so later ones overwrite: last per bucket wins
            age = now - ts(v)
            if age <= timedelta(days=policy.keep_all_days):
                keep.add(v["version"])
            elif age <= timedelta(days=policy.keep_daily_days):
                last_of_bucket["d" + ts(v).strftime("%Y-%m-%d")] = v["version"]
            else:
                last_of_bucket["m" + ts(v).strftime("%Y-%m")] = v["version"]
        keep |= set(last_of_bucket.values())

        doomed = [v for v in live if v["version"] not in keep]

        if policy.max_total_mb > 0:  # size cap: drop the oldest survivors until under it
            cap = policy.max_total_mb * 1024 * 1024
            survivors = [v for v in live if v["version"] in keep]
            total = sum(v["bytes_stored"] for v in survivors)
            for v in survivors[:-1]:
                if total <= cap:
                    break
                doomed.append(v)
                total -= v["bytes_stored"]
        return sorted(doomed, key=ts)

    def prune(self, policy: RetentionPolicy, apply: bool = False,
              now: datetime | None = None) -> list[dict[str, Any]]:
        """Delete files of versions dropped by `policy` (only when apply=True)."""
        doomed = self.plan_prune(policy, now)
        if not apply or not doomed:
            return doomed
        ids = {v["version"] for v in doomed}
        entries = self._read()
        pruned_at = datetime.now(UTC).isoformat(timespec="seconds")
        for e in entries:
            if e["version"] in ids:
                (self.root / e["path"]).unlink(missing_ok=True)
                e["pruned"] = True
                e["pruned_at_utc"] = pruned_at
        self._write(entries)
        self._remove_empty_dirs()
        log.info("Pruned %d version(s)", len(doomed))
        return doomed

    def _remove_empty_dirs(self) -> None:
        for d in sorted((p for p in self.root.rglob("*") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()

    # ---------------------------------------------------------------- stats
    def stats(self) -> dict[str, Any]:
        live = self.versions()
        all_ = self.versions(include_pruned=True)
        return {
            "dataset_id": self.dataset_id,
            "versions_live": len(live),
            "versions_pruned": len(all_) - len(live),
            "pulls_total": sum(v.get("times_seen", 1) for v in all_),
            "bytes_stored": sum(v["bytes_stored"] for v in live),
            "bytes_raw_equivalent": sum(v["bytes_raw"] for v in live),
            "oldest": live[0]["first_seen_utc"] if live else None,
            "latest": live[-1]["version"] if live else None,
        }
