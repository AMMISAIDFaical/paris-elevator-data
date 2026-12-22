"""Inspect and maintain the versioned raw data store.

    paris-elev-data list               # versions (add --all to include pruned ones)
    paris-elev-data stats              # counts and disk usage
    paris-elev-data path [VERSION]     # file of a version (default: latest)
    paris-elev-data prune              # show what the retention policy would delete
    paris-elev-data prune --apply      # ... and delete it
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from paris_elev import config
from paris_elev.ingest.pull_raw import default_policy
from paris_elev.storage.versioned_store import RetentionPolicy, VersionedStore


def _mb(n: int) -> str:
    return f"{n / 1024 / 1024:.2f} MB"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=config.DATASET_ID)
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--all", action="store_true", help="include pruned versions")
    sub.add_parser("stats")
    pa = sub.add_parser("path")
    pa.add_argument("version", nargs="?")
    pr = sub.add_parser("prune")
    pr.add_argument("--apply", action="store_true", help="actually delete (default: dry run)")
    pr.add_argument("--keep-all-days", type=int)
    pr.add_argument("--keep-daily-days", type=int)
    pr.add_argument("--max-total-mb", type=float)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    store = VersionedStore(args.raw_dir, args.dataset)

    if args.cmd == "list":
        print(f"{'version':<18} {'first_seen_utc':<26} {'last_seen_utc':<26} "
              f"{'seen':>4} {'rows':>5} {'stored':>9}")
        for v in store.versions(include_pruned=args.all):
            flag = "  (pruned)" if v.get("pruned") else ""
            print(f"{v['version']:<18} {v['first_seen_utc']:<26} {v['last_seen_utc']:<26} "
                  f"{v.get('times_seen', 1):>4} {v['rows']:>5} {v['bytes_stored']:>9}{flag}")
    elif args.cmd == "stats":
        s = store.stats()
        s["bytes_stored"] = _mb(s["bytes_stored"])
        s["bytes_raw_equivalent"] = _mb(s["bytes_raw_equivalent"])
        print(json.dumps(s, indent=2))
    elif args.cmd == "path":
        v = store.get(args.version) if args.version else store.latest()
        if v is None:
            raise SystemExit("No version stored yet: run paris-elev-pull")
        print(store.path_of(v))
    elif args.cmd == "prune":
        d = default_policy()
        policy = RetentionPolicy(
            keep_all_days=args.keep_all_days if args.keep_all_days is not None else d.keep_all_days,
            keep_daily_days=(args.keep_daily_days if args.keep_daily_days is not None
                             else d.keep_daily_days),
            max_total_mb=args.max_total_mb if args.max_total_mb is not None else d.max_total_mb,
        )
        doomed = store.prune(policy, apply=args.apply)
        verb = "Deleted" if args.apply else "Would delete"
        print(f"{verb} {len(doomed)} version(s), {_mb(sum(v['bytes_stored'] for v in doomed))}"
              f" ({policy})")
        for v in doomed:
            print(f"  {v['version']}")


if __name__ == "__main__":
    main()
