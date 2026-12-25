"""Stage 3b: Adaptive low-wind peak spike-risk price scaler."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nordpool_predict_baltics.config import ZONE_TIMEZONES

DAILY_PRICE_RANK_THRESHOLD = 0.75
MIN_WIND_MULTIPLIER = 1.0
MAX_WIND_MULTIPLIER = 1.05
MIN_LOCAL_DAY_HOURS = 12
WIND_LOOKBACK_DAYS = 365
PRICE_GATE_QUANTILE = 0.60
VOLATILITY_GATE_THRESHOLD = 0.15


def apply_spike_risk_scaler(
    df_window: pd.DataFrame,
    df_history: pd.DataFrame,
    zone: str,
    *,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Scale future top-25% peak hours on volatile low-wind days when price is elevated."""
    out = df_window.copy()
    tz = ZoneInfo(ZONE_TIMEZONES[zone])

    now_ts = now_utc if now_utc is not None else pd.Timestamp.now("UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    future_cutoff = now_ts.ceil("h")

    hist = df_history
    ts_hist: pd.Series | None = None
    if "timestamp" in df_history.columns:
        ts_hist = pd.to_datetime(df_history["timestamp"], utc=True)
        hist_mask = ts_hist < future_cutoff
        hist = df_history.loc[hist_mask]
        ts_hist = ts_hist.loc[hist_mask]

    obs_wind = pd.Series(dtype=float)
    if "baltic_wind_mw" in hist.columns:
        if ts_hist is not None:
            lookback_start = future_cutoff - pd.Timedelta(days=WIND_LOOKBACK_DAYS)
            recent_wind = hist.loc[ts_hist >= lookback_start, "baltic_wind_mw"].dropna()
            obs_wind = (
                recent_wind if len(recent_wind) >= 24 else hist["baltic_wind_mw"].dropna()
            )
        else:
            obs_wind = hist["baltic_wind_mw"].dropna()

    if len(obs_wind) >= 24:
        wind_min_mw = float(obs_wind.quantile(0.05))
        wind_max_mw = float(obs_wind.quantile(0.25))
    else:
        wind_min_mw = 50.0
        wind_max_mw = 200.0

    ts_utc = pd.to_datetime(out["timestamp"], utc=True)
    local_dates = ts_utc.dt.tz_convert(tz).dt.date

    unscaled = out["predicted_unscaled_ckwh"].astype(float)
    daily_rank = unscaled.groupby(local_dates).rank(pct=True, method="average")
    day_counts = local_dates.groupby(local_dates).transform("count")

    price_col = f"price_{zone}"
    obs_price = hist[price_col].dropna() if price_col in hist.columns else pd.Series(dtype=float)
    if len(obs_price) >= 24:
        price_floor = max(0.0, float(obs_price.quantile(PRICE_GATE_QUANTILE)))
        is_elevated_price = unscaled >= price_floor
    else:
        is_elevated_price = unscaled > 0.0

    is_future = ts_utc >= future_cutoff
    is_positive = unscaled > 0.0
    is_full_enough_day = day_counts >= MIN_LOCAL_DAY_HOURS
    is_peak_hour = daily_rank >= DAILY_PRICE_RANK_THRESHOLD
    wind_vals = out["baltic_wind_mw"].astype(float)
    is_low_wind = wind_vals < wind_max_mw
    if "volatile_likelihood" in out.columns:
        vol_vals = pd.to_numeric(out["volatile_likelihood"], errors="coerce").fillna(0.0)
        is_volatile_day = vol_vals >= VOLATILITY_GATE_THRESHOLD
    else:
        is_volatile_day = pd.Series(True, index=out.index, dtype="bool")

    spike_mask = (
        is_future
        & is_positive
        & is_elevated_price
        & is_full_enough_day
        & is_peak_hour
        & is_low_wind
        & is_volatile_day
    )

    denom = max(wind_max_mw - wind_min_mw, 1e-6)
    raw_frac = (wind_max_mw - wind_vals) / denom
    clipped_frac = np.clip(raw_frac, 0.0, 1.0)
    multiplier = MIN_WIND_MULTIPLIER + clipped_frac * (MAX_WIND_MULTIPLIER - MIN_WIND_MULTIPLIER)

    out["spike_risk"] = spike_mask.astype(bool)
    out["predicted_scaled_ckwh"] = np.nan
    out.loc[spike_mask, "predicted_scaled_ckwh"] = np.round(
        unscaled.loc[spike_mask] * multiplier.loc[spike_mask], 4
    )
    out["predicted_ckwh"] = np.where(
        spike_mask,
        out["predicted_scaled_ckwh"],
        np.round(unscaled, 4),
    )
    return out
