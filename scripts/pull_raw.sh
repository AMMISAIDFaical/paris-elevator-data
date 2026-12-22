#!/usr/bin/env bash
# Pull a raw snapshot into the versioned store (dedup + retention included). Usable from cron, e.g. every 15 min:
#   */15 * * * * /path/to/paris_elev/scripts/pull_raw.sh >> /path/to/paris_elev/data/pull.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run paris-elev-pull "$@"
