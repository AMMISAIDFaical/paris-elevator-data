"""Central configuration: paths and data source settings."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PARIS_ELEV_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# Opendatasoft Explore API v2.1 (opendata.paris.fr)
API_BASE_URL = "https://opendata.paris.fr/api/explore/v2.1"
DATASET_ID = "ascenseurs-escalators-tele-surveillance-temps-reel"

HTTP_TIMEOUT_S = 60
HTTP_RETRIES = 3

# --- Raw data versioning & storage limits -------------------------------------------
# Retention (applied after each pull, see storage/versioned_store.py):
#   - every version younger than KEEP_ALL_DAYS is kept
#   - between KEEP_ALL_DAYS and KEEP_DAILY_DAYS: only the last version of each day
#   - older than KEEP_DAILY_DAYS: only the last version of each month
#   - the latest version is always kept
RETENTION_KEEP_ALL_DAYS = int(os.environ.get("PARIS_ELEV_KEEP_ALL_DAYS", "30"))
RETENTION_KEEP_DAILY_DAYS = int(os.environ.get("PARIS_ELEV_KEEP_DAILY_DAYS", "365"))
# Hard cap on the dataset's raw folder; oldest versions go first when exceeded (0 = no cap).
RETENTION_MAX_TOTAL_MB = float(os.environ.get("PARIS_ELEV_MAX_TOTAL_MB", "1024"))
# Refuse to pull when the disk has less free space than this.
MIN_FREE_DISK_MB = float(os.environ.get("PARIS_ELEV_MIN_FREE_DISK_MB", "500"))

# --- MLflow ----------------------------------------------------------------------------
# Local SQLite backend (tracking + model registry) and a local artifact folder.
# Point PARIS_ELEV_MLFLOW_URI at a shared MLflow server later without code changes.
MLFLOW_TRACKING_URI = os.environ.get(
    "PARIS_ELEV_MLFLOW_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
MLFLOW_ARTIFACT_DIR = Path(os.environ.get(
    "PARIS_ELEV_MLFLOW_ARTIFACTS", PROJECT_ROOT / "mlartifacts"))
MLFLOW_EXPERIMENT = "paris-elev"
CHAMPION_ALIAS = "champion"
