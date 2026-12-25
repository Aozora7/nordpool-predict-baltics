# nordpool-predict-baltics

**7-day hourly Nord Pool day-ahead spot price predictions for Latvia (`LV`), Estonia (`EE`), and Lithuania (`LT`) in `c/kWh` (ex-VAT), published automatically as JSON via GitHub Actions.**

> **Attribution:** This project is a clean-room Baltic implementation replicating the modeling methodology of [`vividfog/nordpool-predict-fi`](https://github.com/vividfog/nordpool-predict-fi) (MIT License). All Baltic data ingestion, hydrology features, Parquet caching, and multi-zone JSON publishing were built from scratch using free, keyless open APIs.

---

## Methodology & Baltic Adaptations

Like `nordpool-predict-fi`, `nordpool-predict-baltics` trains fresh XGBoost models on historical hourly data (2023–present) and predicts 7 days ahead from weather and grid drivers using a three-stage pipeline:

1. **Stage 1 — Generation Sub-Models (`XGBRegressor`):**
   - **Baltic Wind (`baltic_wind_mw`):** Predicts combined `LV + EE + LT` onshore wind generation from 10m/100m wind speeds and temperatures across 9 Baltic weather stations.
   - **Latvia Daugava Hydro (`hydro_lv_mw`):** Predicts Latvia run-of-river hydro generation (Pļaviņas / Ķegums / Rīga cascade) from **Daugava & Nemunas river discharge forecasts**, 5-day rolling precipitation, and snow depth.
2. **Stage 2 — Daily Volatility Classifier (`XGBClassifier`):**
   - Labels high-variance days (top 20% daily price variance) and predicts `volatile_likelihood` per day from daily wind, hydro, nuclear, import capacity, solar, and holiday aggregates.
3. **Stage 3 — Hourly Spot Price Ensemble + Spike-Risk Scaler (`XGBRegressor`):**
   - Trains a 50/50 **`PseudoHuber(slope=3.0)` + `SquaredError` XGBoost ensemble** per bidding zone (`lv`, `ee`, `lt`) on local Baltic time (EET/EEST), Heating Degree Days (HDD), 24h/72h weather & generation persistence, Dunkelflaute scarcity ratios, local + regional weather, generation sub-models, Finland nuclear output, JAO interconnector capacities (`FI→EE` EstLink, `SE4→LT` NordBalt), river discharge, and local public holidays.
   - Applies an adaptive low-wind peak **spike-risk scaler** (`1.0x–1.05x`) to future top-25% daily peak hours when Stage 2 `volatile_likelihood >= 0.15`, predicted price exceeds the historical 60th percentile, forecasted Baltic wind falls in the trailing 365-day bottom 25th percentile, and the local day has at least 12 forecast hours.

### Data Sources (Free, No API Key Required)

| Signal | Source | Notes |
| --- | --- | --- |
| Spot prices (`LV`, `EE`, `LT`) | [Elering NPS API](https://dashboard.elering.ee/api/nps/price) ([Energy-Charts](https://api.energy-charts.info/) fallback) | Aggregated to hourly means (`c/kWh` ex-VAT) |
| Weather, solar, precip, snow | [Open-Meteo Archive & Forecast](https://open-meteo.com/) | 9 Baltic stations + 7 Nordic/EU wind & temp hubs |
| River discharge (Daugava, Nemunas) | [Open-Meteo Flood API](https://open-meteo.com/en/docs/flood-api) | Historical + 10-day GloFAS discharge forecast |
| Historical wind, hydro, FI nuclear | [Energy-Charts `public_power`](https://api.energy-charts.info/) | Hourly/15-min resampled generation back to 2023 |
| Interconnector capacities | [JAO Nordic `maxBorderFlow`](https://publicationtool.jao.eu/nordic/maxBorderFlow/) | `FI→EE` (EstLink) & `SE4→LT` (NordBalt) since Oct 2024 |
| Public holidays (`LV`, `EE`, `LT`) | Python [`holidays`](https://pypi.org/project/holidays/) | Evaluated offline in each zone's local timezone |

---

## Fetching Published JSON Predictions

When the GitHub Actions workflow runs, it publishes the latest JSON files to an orphan **`predictions`** branch (single force-updated commit, zero repository bloat), caches both the historical Parquet dataset (`history.parquet`) and the live out-of-sample forecast archive (`prediction_archive.parquet`) in a GitHub Release (`dataset-latest`), and deploys the static dashboard to GitHub Pages (**`https://nordpool.aozora.one`**).

Your application can fetch raw JSON directly over HTTPS:

```text
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/index.json
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/lv/forecast.json
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/lv/history.json
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/lv/prediction.json
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/lv/prediction_scaled.json
https://raw.githubusercontent.com/<OWNER>/<REPO>/predictions/lv/averages.json
```

Replace `lv` with `ee` or `lt` for Estonia or Lithuania.

### Output Files Per Zone

- **`<zone>/forecast.json`** — Structured JSON for downstream apps:
  ```json
  {
    "zone": "LV",
    "timezone": "Europe/Riga",
    "unit": "c/kWh",
    "vat_included": false,
    "resolution": "1h",
    "generated_at": "2026-12-18T12:30:00Z",
    "model_metrics": { "...": "..." },
    "daily_averages": [
      {
        "date": "2026-12-18",
        "timestamp_ms": 1797544800000,
        "avg_predicted_ckwh": 9.42,
        "min_predicted_ckwh": 4.15,
        "max_predicted_ckwh": 16.80
      }
    ],
    "hourly": [
      {
        "timestamp": "2026-12-18T00:00:00Z",
        "timestamp_ms": 1797552000000,
        "predicted_ckwh": 7.85,
        "predicted_unscaled_ckwh": 7.85,
        "actual_ckwh": 8.12,
        "spike_risk": false,
        "volatile_likelihood": 0.23,
        "baltic_wind_mw": 412.5,
        "hydro_lv_mw": 380.0
      }
    ]
  }
  ```
- **`<zone>/history.json`** — Multi-horizon (`1d`, `3d`, `7d` ahead) comparison of strictly out-of-sample archived forecasts issued *before* Nord Pool published actual spot prices against realized Elering prices (populates over the first 1–7 days after archiving starts).
- **`<zone>/prediction.json`** — `[[timestamp_ms, predicted_ckwh], ...]` (yesterday local midnight through +7 days, `nordpool-predict-fi` compatible)
- **`<zone>/prediction_scaled.json`** — `[[timestamp_ms, scaled_ckwh_or_null], ...]` (future hours only)
- **`<zone>/averages.json`** — `[[local_day_start_utc_ms, avg_predicted_ckwh], ...]`

---

## Local Usage with `uv`

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Run full pipeline (auto-backfills from 2023-01-01 if data/history.parquet is missing)
uv run nordpool-predict-baltics run --db data/history.parquet --output output --zones lv,ee,lt

# Inspect cached Parquet dataset coverage
uv run nordpool-predict-baltics inspect --db data/history.parquet

# Run a point-in-time backtest against Elering actual prices and render an HTML chart
uv run nordpool-predict-baltics backtest --cutoff 2026-12-04 --days 14 --zones lv,ee,lt

# Assemble the static GitHub Pages site locally and preview it
uv run nordpool-predict-baltics build-site --site site --output output --dest _site
python -m http.server -d _site 8000

# Run linter and unit tests
uv run ruff check .
uv run pytest -v
```

---

## GitHub Actions Setup

1. Create a new GitHub repository and push `main`:
   ```bash
   git remote add origin https://github.com/<OWNER>/<REPO>.git
   git push -u origin main
   ```
2. Ensure GitHub Actions has **Read and write permissions** (`Settings → Actions → General → Workflow permissions`).
3. Enable GitHub Pages with **GitHub Actions** as the source (`Settings → Pages → Build and deployment → Source: GitHub Actions`).
   - Add a `CNAME` DNS record for `nordpool.aozora.one` pointing to `<OWNER>.github.io`. The repository ships `site/CNAME` and `site/.nojekyll` automatically.
   - Once DNS resolves, set the custom domain to `nordpool.aozora.one` in **Settings → Pages** and enable **Enforce HTTPS**.
4. Open **Actions → Update Baltic Predictions → Run workflow** to bootstrap the `dataset-latest` Release (`history.parquet` + `prediction_archive.parquet`), the `predictions` branch, and the first GitHub Pages deployment.
   - Scheduled updates then run automatically every 6 hours (`15 1,7,13,19 * * *` UTC).
   - Pushing edits under `site/` to `main` triggers **Deploy GitHub Pages** automatically without retraining the model.
   - Optionally check **Force full historical backfill** in `workflow_dispatch` if you ever want to rebuild `history.parquet` from scratch (the live `prediction_archive.parquet` is always preserved).

---

## License

MIT License — see [LICENSE](LICENSE).
Original methodology by [`vividfog/nordpool-predict-fi`](https://github.com/vividfog/nordpool-predict-fi).
