# paris-elevator-data

Data project on the real-time remote monitoring of elevators and escalators in Paris
public buildings.

Source: [opendata.paris.fr – ascenseurs-escalators-tele-surveillance-temps-reel](https://opendata.paris.fr/explore/assets/ascenseurs-escalators-tele-surveillance-temps-reel/)
(Opendatasoft Explore API v2.1).

Code: MIT (see `LICENSE`). Data in `data/raw/`: © Ville de Paris, under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/) of opendata.paris.fr.

## Setup

```bash
uv sync
```

## Pull raw data

```bash
uv run paris-elev-pull                        # pull + store a new version (if changed) + apply retention
uv run paris-elev-pull --no-prune             # same, without retention
./scripts/pull_raw.sh                         # cron-friendly wrapper
```

## Use without cloning

- **Python package**: download the `.whl` from the latest
  [Release](https://github.com/AMMISAIDFaical/paris-elevator-data/releases), then
  `pip install paris_elev-*.whl && paris-elev-pull`.
- **Docker** ([package](https://github.com/AMMISAIDFaical/paris-elevator-data/pkgs/container/paris-elevator-data)):
  `docker run --rm -v "$PWD/data:/data" ghcr.io/ammisaidfaical/paris-elevator-data`
- **Data only**: each Release also has a `raw-data-vX.Y.Z.tar.gz` snapshot of `data/raw/`.

To publish a new release: bump `version` in `pyproject.toml`, commit, then
`git tag vX.Y.Z && git push origin vX.Y.Z`. `.github/workflows/release.yml` runs the tests,
builds the package and the Docker image, and publishes both.

## Automatic pulls (GitHub Actions)

`.github/workflows/pull-data.yml` runs on GitHub every hour (minute 17, UTC): it pulls,
stores a new version if the data changed, applies retention, and commits `data/raw/` back
to the repo. Nothing runs on your machine. Run it by hand from the repo's **Actions** tab
→ *Pull raw data* → *Run workflow*. Run `git pull` locally to get the latest data.

## Raw data versioning

Every pull goes into a versioned store:

```
data/raw/ascenseurs-escalators-tele-surveillance-temps-reel/
  manifest.jsonl                                     # version catalog, one JSON line per version
  2026/12/22/<dataset>_20261222T120352Z.csv.gz       # raw export as-is (';', UTF-8 BOM), gzipped
```

- **Version** = a distinct state of the dataset, identified by its pull time (UTC) and a
  SHA-256 of its content (insensitive to row order). Each entry records `first_seen_utc`,
  `last_seen_utc`, `times_seen`, `rows`, `parent` (previous version) and source metadata.
- **Dedup**: a pull identical to the latest version writes no file, it only updates
  `last_seen_utc`. The source refreshes about hourly, so most 15-min pulls cost nothing.
- **Compression**: gzip, about 5x smaller. pandas reads `.csv.gz` directly.

```bash
uv run paris-elev-data list            # versions (--all to include pruned ones)
uv run paris-elev-data stats           # counts + disk usage
uv run paris-elev-data path [VERSION]  # file of a version (default: latest)
uv run paris-elev-data prune           # dry run of the retention policy (--apply to delete)
```

### Storage limits

Applied automatically after each pull (settings in `src/paris_elev/config.py`, overridable
with environment variables):

| Rule | Default | Env var |
|---|---|---|
| Keep every version younger than | 30 days | `PARIS_ELEV_KEEP_ALL_DAYS` |
| Then keep the last version of each day, up to | 365 days | `PARIS_ELEV_KEEP_DAILY_DAYS` |
| Older: keep the last version of each month | forever | |
| Hard cap on the dataset folder (oldest go first) | 1024 MB | `PARIS_ELEV_MAX_TOTAL_MB` (0 = off) |
| Refuse to pull below this free disk space | 500 MB | `PARIS_ELEV_MIN_FREE_DISK_MB` |

The latest version is never deleted. Pruned versions stay in the manifest marked
`"pruned": true`, so the history of what existed remains.

Rough size: about 7 KB per version. With hourly changes, that is about 170 KB/day,
5 MB for the 30-day window, and well under 10 MB/year after thinning.

The data directory can be overridden with `PARIS_ELEV_DATA_DIR`.

## Notebooks

Run `git pull` first to get the latest hourly data, then open in VS Code with the `.venv` kernel.

| Notebook | What it does |
|---|---|
| `01_explore_raw.ipynb` | one snapshot: columns, statuses, map |
| `02_timeseries_eda.ipynb` | all versions as an equipment × hour panel: data quality (stale records), reporting cadence, outages, availability |
| `03_baseline_models.ipynb` | baselines built on the EDA: status in 6 h (vs persistence), new failure within 12 h |

Shared code: `src/paris_elev/timeseries.py` (panel, de-staling, events, outages) and
`src/paris_elev/viz.py` (chart style).

## Train models (MLflow)

```bash
git pull                    # latest hourly data
uv run paris-elev-train     # train, compare, register (--task status|onset for one task)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://localhost:5001
```

| Task | Question | Registered model | Best model chosen by |
|---|---|---|---|
| `status` | down in 6 hours? | `paris-elev-status-6h` | change accuracy, then balanced accuracy |
| `onset` | will a working equipment fail within 12 hours? | `paris-elev-onset-12h` | PR-AUC, then ROC-AUC |

- **Tracking**: one run per candidate (parameters, metrics, model, data version).
- **Registry**: the best candidate becomes a new version with the `champion` alias. Simple
  baselines compete too and win ties, so a learned model is served only if it scores higher.
- Every training run promotes its own best model. Scores from different days are not compared,
  because each run is tested on a different period.
- `mlflow.db` and `mlartifacts/` are local and git-ignored. Set `PARIS_ELEV_MLFLOW_URI` to use a
  shared MLflow server.

## API (Flask)

Needs at least one training run, since it serves the `champion` models from the registry.

```bash
uv run flask --app api.app run --port 8000
curl "localhost:8000/predict/onset/latest"
curl "localhost:8000/predict/status/latest?identifiant=11501_A"
```

| Endpoint | Returns |
|---|---|
| `GET /health` | liveness |
| `GET /models` | champion of each task: version, metrics, data version |
| `GET /predict/<task>/latest` | every equipment scored on the latest local data, highest score first |
| `POST /predict/<task>` | scores for your own rows: `{"instances": [{"is_down": 0, ...}]}` |

A newly trained champion is picked up without a restart. `score` ranks equipment; it is not a
calibrated probability. This is Flask's development server with no authentication: keep it local.

## Layout

```
src/paris_elev/
  config.py               paths + API settings
  ingest/opendata_paris.py   API client (metadata, CSV export, retries)
  ingest/pull_raw.py         CLI: pull a snapshot into the versioned store
  storage/versioned_store.py versioning, dedup, gzip, retention
  storage/cli.py             CLI: list / stats / path / prune
  timeseries.py              equipment x hour panel, stale-record cleaning, outages
  ml/                        tasks, features, split, models, metrics, training, registry
api/                      Flask API: app.py (endpoints), service.py (models + data)
scripts/pull_raw.sh       wrapper for cron
data/raw/                 versioned raw data, committed hourly
data/{interim,processed}/ derived data, git-ignored
notebooks/                exploration (open in VS Code, select the .venv kernel)
tests/
```

## Tests

```bash
uv run pytest
```
