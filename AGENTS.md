# AGENTS.md

Guidance and preserved context for agents working in `nordpool-predict-baltics`.

## 1. Project Overview & Lineage

- **Purpose:** 7-day hourly Nord Pool day-ahead spot price predictor for Latvia (`LV`), Estonia (`EE`), and Lithuania (`LT`) in `c/kWh` (ex-VAT), built as a clean-room implementation of [`vividfog/nordpool-predict-fi`](https://github.com/vividfog/nordpool-predict-fi) (MIT License).
- **Zero mandatory keys:** Every active data source is free and keyless. `ENTSO_E_API_KEY` in `src/nordpool_predict_baltics/sources/entsoe_outages.py` is only an optional placeholder hook.
- **Downstream consumers & JSON contract:**
    - The external desktop app [`Aozora7/dayahead`](https://github.com/Aozora7/dayahead) (and any other consumer) fetches `https://raw.githubusercontent.com/Aozora7/nordpool-predict-baltics/predictions/{zone}/forecast.json` (plus `index.json`, `prediction.json`, `prediction_scaled.json`, `averages.json`, and `history.json`).
    - Preserve existing JSON keys, `c/kWh` ex-VAT units, and the orphan `predictions` branch layout. Always serialize strict JSON (`allow_nan=False`).
- **GitHub Pages dashboard:** Static site in `site/` deploys to `https://nordpool.aozora.one` using zero-dependency vanilla HTML/CSS/JS matching the dark interactive SVG style of `src/nordpool_predict_baltics/backtest_viz.py`.

## 2. Development & Verification Commands

- **Python tooling:** Python 3.12+ managed with `uv`.
    ```bash
    uv sync --dev
    uv run ruff check .
    uv run pytest -v
    ```
- **Ruff config (`pyproject.toml`):** `line-length = 100`, `target-version = "py312"`, rules `E, F, I, W`.
- **Tests:** Fully offline (synthetic data & mocks) — do not introduce live network calls into `tests/`.
- **Frontend syntax check:**
    ```bash
    node --check site/app.js
    ```
- **CLI subcommands (`nordpool-predict-baltics`):**
    - `run` — incremental update (or auto-backfill if DB missing), Stage 1–3 modeling, JSON + archive export.
    - `backfill` — full historical backfill into Parquet.
    - `inspect` — summarize Parquet coverage and latest timestamps.
    - `backtest` — local point-in-time evaluation vs. Elering actuals (`backtest_report.html` + `.json`).
    - `build-site` — assemble `site/` + published JSONs into `_site/`.
- **Local site preview:**
    ```bash
    uv run nordpool-predict-baltics build-site --site site --output output --dest _site
    python -m http.server -d _site 8000
    ```
- **Git hygiene:** `data/`, `output/`, `_site/`, and `*.parquet` are gitignored. Never commit Parquet caches or generated outputs to `main`. Commit work in reasonable, self-contained increments.

## 3. Repository Map & Data Persistence

- `src/nordpool_predict_baltics/`
    - `config.py` — zone definitions (`lv`, `ee`, `lt`), timezones (`Europe/Riga`, `Europe/Tallinn`, `Europe/Vilnius`), weather/wind/river station lists, `JAO_FLOW_BASED_START_UTC`.
    - `http_client.py` — shared `requests.Session` and retry/backoff helper.
    - `sources/` — Elering NPS + Energy-Charts prices (`prices.py`), Open-Meteo weather/solar/precip/snow (`weather.py`), Open-Meteo Flood river discharge (`hydrology.py`), Energy-Charts generation (`generation.py`), JAO Nordic `maxBorderFlow` (`imports.py`), offline holidays (`holidays_src.py`), optional ENTSO-E hook (`entsoe_outages.py`).
    - `dataset.py` — Parquet load/save, full backfill, incremental upsert, and future-tail forward-fill.
    - `features.py` — cyclical/local-time encodings, HDD, regional weather aggregates, strictly causal rolling persistence, and `add_generation_derived_features` (Dunkelflaute indices).
    - `models/` — Stage 1 wind (`wind_model.py`) & Latvia hydro (`hydro_model.py`), Stage 2 daily volatility classifier (`volatility_model.py`), Stage 3 price ensemble (`price_model.py`), and gated spike-risk scaler (`scaler.py`).
    - `exporter.py` — strict JSON writers for `<zone>/{forecast,prediction,prediction_scaled,averages}.json` and `index.json`.
    - `archive.py` — out-of-sample live prediction archive (`prediction_archive.parquet`) and multi-horizon `<zone>/history.json` exporter.
    - `backtest.py` / `backtest_viz.py` — local diagnostic zero-leakage backtest engine and standalone interactive HTML report generator.
    - `site_builder.py` — static Pages assembler (copies `site/` including dotfiles `CNAME` & `.nojekyll`, copies `output/index.json` + zone JSON folders, explicitly excludes `backtest*` dirs).
    - `cli.py` — Typer CLI entry point.
- `site/` — `index.html`, `style.css`, `app.js`, `CNAME` (`nordpool.aozora.one`), `.nojekyll`.
- **Storage split (zero repo bloat on `main`):**
    - GitHub Release `dataset-latest` stores `history.parquet` (2023–present raw features) and `prediction_archive.parquet` (365-day retention of out-of-sample live forecasts).
    - Orphan branch `predictions` is force-updated each run with only the latest JSON files.
    - GitHub Pages deploys the assembled `_site/` artifact via Actions.

## 4. Key Design Decisions & Methodology Guardrails

- **Hourly (1h) resolution, not 15-minute:**
    - Nord Pool/SDAC moved to 15-minute intervals in October 2025, but Open-Meteo Archive only provides **hourly** historical weather (and >2-day 15-minute forecast values are interpolated). Hourly resolution keeps ~4 years of training history (2023–present). `prices.py` and `generation.py` resample 15-min observations to UTC hourly means.
- **Strict zero-leakage archiving (`archive.py`):**
    - Only archive rows where `target_timestamp >= issued_at.ceil("h")` **and** `price_<zone>` is still `NaN` at run time.
    - Elering publishes day-ahead prices around ~11:45 UTC (~13:45 EET); once published, those hours enter model training and must never be logged as forecasts.
- **No synthetic backtests on the public website:**
    - `update_dataset` overwrites historical rows with Open-Meteo Archive **reanalysis** weather rather than archived NWP forecasts. Point-in-time backtests therefore measure model skill given accurate weather, not real multi-day weather forecast error.
    - Keep `backtest` strictly as a local diagnostic CLI tool; the public site displays archived live predictions only.
- **Archive horizon tolerance windows (`archive.py`):**
    - `1d`: target `24h` (window `12–42h`)
    - `3d`: target `72h` (window `54–90h`)
    - `7d`: target `168h` (window `144–192h`)
    - These wide windows prevent midnight/DST gaps (e.g., the `01:15 UTC` run covers `00:00 UTC` +7 days at `166.75h` lead time, and EET/EEST pre-publication `1d` lead times span ~13.75–37.75h).

## 5. ML Benchmark Findings (Multi-Regime Ablations & Live Audit)

Validated across 8 challenging historical regimes (Jan 2024 cold snap, Jun 2025 negative solar prices, Oct 2025 100 c/kWh spikes, Nov 2025 volatility, Jan 2026 winter cold snap, Mar 2026 Daugava hydro surge, Nov 2026 decoupling, Dec 2026 recent), a 15-window × 3-zone (7,557 out-of-sample zone-hours) benchmark, and the first week of live archived forecasts (Dec 19–25, 2026):

- **Keep:**
    - Local `Europe/Riga` time encodings (`hour_local`, `hour_local_sin/cos`, `dow_local_sin/cos`, `is_weekend`) to prevent 1-hour DST peak shifts.
    - Baltic/Nordic HDD, regional weather aggregates, strictly causal 24h/72h rolling persistence, `solar_ramp_3h`, and `dunkelflaute_idx` / `regional_dunkelflaute_idx` (`add_generation_derived_features`).
    - 50/50 `PseudoHuber(huber_slope=3.0)` + `SquaredError` XGBoost ensemble (`learning_rate=0.025`, `n_estimators=min(1800, max(300, train_rows))`). Confirmed as exact MAE optimum across the 15-window sweep (`3.9546` vs `4.0112` Huber-only and `3.9950` L2-only). Pure MSE was distorted by 100+ c/kWh spikes, and random-split early stopping over-selected ~4,000 trees due to adjacent correlated hours.
    - Volatility-gated spike scaler (`VOLATILITY_GATE_THRESHOLD = 0.15`, `MAX_WIND_MULTIPLIER = 1.05`) combined with trailing 365-day wind quantiles, `p60` price gate, and `>=12h` full-day guard in `scaler.py`, plus `price_count >= 12` guard in `volatility_model.py`.
        - *Why (`2026-12-25` live audit):* Stage 2 `volatile_likelihood` is well-calibrated out-of-sample (`ROC-AUC = 0.651` over 724 days in 2025–2026), but the original ungated `1.20x` scaler ignored it and fired on calm winter/holiday days (`p60 ≈ 10.2 c/kWh`), hurting 15-window MAE (`3.9546 → 3.9815`, 47.8% hit rate) and live 1d MAE (`+0.24` to `+0.32 c/kWh` across all 3 zones). Gating on `volatile_likelihood >= 0.15` and moderating to `1.05x` lifts the spike-row hit rate to `66.3%`, beats the ungated scaler on 15-window MAE (`3.9546`) and RMSE (`8.4448`), and removes calm-week/Christmas false positives.
- **Avoid re-introducing without broad 3-zone seasonal validation (previously regressed):**
    - Additive out-of-sample bias/level shifting (did not generalize across mean-reverting windows).
    - Rolling 180-day `p99` wind capacity-proxy load-factor normalization and extra Stage 1 wind/hydro features (worsened 12-window MAE: wind `164.6 → 170.2 MW`, hydro `93.1 → 95.8 MW`). Note: single-week Stage 1 hydro under-prediction (e.g., Dec 20–23, 2026 thaw dispatch) averages out to near-zero bias (`-6.2 MW`) over a 13-window 2025–2026 seasonal check.
    - Raw time-decay sample weights on wind (degraded 2025–2026 MAE).
- **Known structural edge case:** Sharp `LT`-only upward price decoupling (e.g., `2026-12-04` when `LT` spiked to `70.84` c/kWh while `LV` peaked at `28.32`) and intra-Baltic `EE`–`LV`–`LT` spreads (e.g., `2026-12-20..21`) are not represented in Nordic JAO capacities (`FI→EE`, `SE4→LT`) because Polish/Lithuanian links such as LitPol Link and intra-Baltic limits are outside that dataset.

## 6. External API Quirks & CI/CD Rules

- **JAO `maxBorderFlow` (`sources/imports.py`):**
    - Strictly enforces a **48-hour max request window** (larger ranges fail with `HTTP 400`).
    - Data begins at `2024-10-29T00:00:00Z` (`JAO_FLOW_BASED_START_UTC`).
    - Transient zero total-capacity glitches are replaced with `NaN` and forward-filled.
- **HTTP client (`http_client.py`):**
    - Retry only `408, 429, 500, 502, 503, 504` and honor `Retry-After`. Fast-fail deterministic non-retryable `4xx` responses.
    - Occasional `429`s during a full 4-year backfill are expected and recover automatically; regular 7-day incremental runs hit zero `429`s.
- **Energy-Charts (`sources/generation.py`):**
    - Fetch in 365-day chunks (falling back to 90-day sub-chunks only when the failed chunk spans `>= 90` days) to minimize `429` rate limits and avoid doubling retries on short incremental windows during `503` outages (seen Dec 24, 2026; Stage 1 wind/hydro and `fi_nuclear_mw` forward-fill handle outages gracefully).
- **GitHub Actions runtime & versions:**
    - Keep actions on Node 24–compatible versions: `actions/checkout@v6`, `astral-sh/setup-uv@v10.4.2` (explicitly pinned — `setup-uv` v8+ stopped moving floating major tags), `actions/upload-pages-artifact@v5`, `actions/deploy-pages@v4`.
- **Schedule & backfill safety (`update-predictions.yml`):**
    - Cron `15 1,7,13,19 * * *` runs in **UTC** (`03:15/09:15/15:15/21:15 EET`, `04:15/10:15/16:15/22:15 EEST`), with typical GitHub load delays of 5–30 min. Note GitHub pauses scheduled workflows on public repos after 60 days without commits to `main`.
    - When `force_backfill` is enabled, skip downloading `history.parquet` only — **always** download and preserve `prediction_archive.parquet`.
- **Frontend (`site/`):**
    - Keep all asset and data fetches relative (`./`), preserve `site/CNAME` (`nordpool.aozora.one`) and `site/.nojekyll`, and avoid adding build steps or external CDN dependencies.
