"""Parquet dataset persistence, full backfill, and incremental update pipeline."""

import logging
from pathlib import Path

import pandas as pd

from nordpool_predict_baltics.config import DEFAULT_HISTORY_START_DATE, ZONES
from nordpool_predict_baltics.http_client import build_session
from nordpool_predict_baltics.sources import ensure_utc_timestamp, to_utc_hourly_ns
from nordpool_predict_baltics.sources.entsoe_outages import log_entsoe_status
from nordpool_predict_baltics.sources.generation import fetch_generation
from nordpool_predict_baltics.sources.holidays_src import add_holidays
from nordpool_predict_baltics.sources.hydrology import fetch_river_discharge
from nordpool_predict_baltics.sources.imports import fetch_jao_import_capacity
from nordpool_predict_baltics.sources.prices import fetch_spot_prices
from nordpool_predict_baltics.sources.weather import (
    fetch_baltic_weather,
    fetch_regional_wind_and_temp,
)

logger = logging.getLogger(__name__)

FORWARD_FILL_TAIL_COLS = (
    "fi_nuclear_mw",
    "border_FI_EE",
    "border_SE4_LT",
    "baltic_import_capacity_mw",
)


def _forecast_horizon_end_utc(now_utc: pd.Timestamp, forecast_days: int = 7) -> pd.Timestamp:
    base = now_utc.ceil("h")
    end_day = (base + pd.Timedelta(days=forecast_days)).replace(
        hour=23, minute=0, second=0, microsecond=0
    )
    return ensure_utc_timestamp(end_day)


def _build_timeline(start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    idx = pd.date_range(start=start_utc, end=end_utc, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": to_utc_hourly_ns(idx)})


def _merge_sources(
    timeline: pd.DataFrame,
    frames: list[pd.DataFrame],
) -> pd.DataFrame:
    merged = timeline.copy()
    merged["timestamp"] = to_utc_hourly_ns(merged["timestamp"])
    for frame in frames:
        if frame is None or frame.empty or "timestamp" not in frame.columns:
            continue
        f = frame.copy()
        f["timestamp"] = to_utc_hourly_ns(f["timestamp"])
        f = f.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        merged = pd.merge(merged, f, on="timestamp", how="left")
    return merged


def _forward_fill_future_tail(df: pd.DataFrame, tail_start_utc: pd.Timestamp) -> pd.DataFrame:
    """Forward-fill slowly changing capacity/nuclear series into future hours only."""
    out = df.sort_values("timestamp").reset_index(drop=True)
    tail_mask = out["timestamp"] >= tail_start_utc
    for col in FORWARD_FILL_TAIL_COLS:
        if col not in out.columns:
            continue
        # Only forward-fill starting from recent history so pre-2024 JAO NaNs stay intact
        recent_start = tail_start_utc - pd.Timedelta(days=14)
        recent_mask = out["timestamp"] >= recent_start
        if recent_mask.any():
            filled = out.loc[recent_mask, col].ffill()
            out.loc[tail_mask, col] = filled.loc[tail_mask]
    return out


def _fetch_window_dataset(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    *,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    log_entsoe_status()
    session = build_session()

    # Fetch 5 extra days of Baltic weather before start_utc so 120h rolling precip sum is exact
    weather_start = (start_utc - pd.Timedelta(days=5)).date()
    end_date = end_utc.date()
    start_date = start_utc.date()

    prices_df = fetch_spot_prices(start_utc, end_utc, session=session, zones=zones)
    baltic_weather_df = fetch_baltic_weather(
        weather_start, end_date, include_forecast=True, session=session
    )
    if not baltic_weather_df.empty:
        baltic_weather_df = baltic_weather_df[baltic_weather_df["timestamp"] >= start_utc].copy()

    regional_weather_df = fetch_regional_wind_and_temp(
        start_date, end_date, include_forecast=True, session=session
    )
    hydro_df = fetch_river_discharge(start_date, end_date, include_forecast=True, session=session)
    gen_df = fetch_generation(start_date, end_date, session=session)
    jao_df = fetch_jao_import_capacity(start_utc, end_utc, session=session)

    timeline = _build_timeline(start_utc, end_utc)
    merged = _merge_sources(
        timeline,
        [prices_df, baltic_weather_df, regional_weather_df, hydro_df, gen_df, jao_df],
    )
    merged = add_holidays(merged, zones=zones)
    return merged


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load dataset from Parquet and normalize UTC hourly timestamps."""
    df = pd.read_parquet(path)
    df["timestamp"] = to_utc_hourly_ns(df["timestamp"])
    return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist dataset to Parquet with Snappy compression."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = df.copy()
    clean["timestamp"] = to_utc_hourly_ns(clean["timestamp"])
    clean = (
        clean.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    )
    clean.to_parquet(out_path, index=False, compression="snappy")
    logger.info("Saved %d rows (%d columns) to %s", len(clean), len(clean.columns), out_path)
    return out_path


def backfill_dataset(
    *,
    start_date: str = DEFAULT_HISTORY_START_DATE,
    path: str | Path | None = None,
    forecast_days: int = 7,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    """Fetch full historical + forecast dataset from start_date and optionally save to Parquet."""
    now_utc = ensure_utc_timestamp(pd.Timestamp.now("UTC"))
    start_utc = ensure_utc_timestamp(f"{start_date}T00:00:00Z")
    end_utc = _forecast_horizon_end_utc(now_utc, forecast_days=forecast_days)

    logger.info("Starting full backfill from %s to %s", start_utc, end_utc)
    df = _fetch_window_dataset(start_utc, end_utc, zones=zones)
    df = _forward_fill_future_tail(df, now_utc.floor("h"))

    if path is not None:
        save_dataset(df, path)
    return df


def update_dataset(
    df_existing: pd.DataFrame,
    *,
    lookback_days: int = 7,
    forecast_days: int = 7,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    """Incrementally refresh recent history and future forecast window into df_existing."""
    now_utc = ensure_utc_timestamp(pd.Timestamp.now("UTC"))
    end_utc = _forecast_horizon_end_utc(now_utc, forecast_days=forecast_days)
    default_start = (now_utc - pd.Timedelta(days=lookback_days)).floor("h")

    existing = df_existing.copy()
    existing["timestamp"] = to_utc_hourly_ns(existing["timestamp"])

    # If the stored dataset hasn't been updated for > lookback_days, catch up from last price
    price_col = f"price_{zones[0]}"
    if price_col in existing.columns and existing[price_col].notna().any():
        last_price_ts = existing.loc[existing[price_col].notna(), "timestamp"].max()
        catchup_start = (last_price_ts - pd.Timedelta(days=2)).floor("h")
        start_utc = min(default_start, catchup_start)
    else:
        start_utc = default_start

    logger.info("Incremental update window: %s to %s", start_utc, end_utc)
    fresh = _fetch_window_dataset(start_utc, end_utc, zones=zones)

    existing_idx = existing.set_index("timestamp")
    fresh_idx = fresh.set_index("timestamp")

    # Ensure any newly introduced columns exist in existing_idx
    for col in fresh_idx.columns:
        if col not in existing_idx.columns:
            existing_idx[col] = pd.NA

    # Upsert fresh window: prefer non-null fresh values, keep existing where fresh is NaN
    combined_idx = fresh_idx.combine_first(existing_idx)
    combined = combined_idx.reset_index().sort_values("timestamp").reset_index(drop=True)
    combined["timestamp"] = to_utc_hourly_ns(combined["timestamp"])
    combined = _forward_fill_future_tail(combined, now_utc.floor("h"))
    return combined
