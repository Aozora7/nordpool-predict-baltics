"""Stage 3b: Adaptive low-wind peak spike-risk price scaler."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nordpool_predict_baltics.config import ZONE_TIMEZONES

DAILY_PRICE_RANK_THRESHOLD = 0.75
MIN_WIND_MULTIPLIER = 1.0
MAX_WIND_MULTIPLIER = 1.35


def apply_spike_risk_scaler(
    df_window: pd.DataFrame,
    df_history: pd.DataFrame,
    zone: str,
    *,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Scale future top-25% daily price hours when forecasted Baltic wind is in low percentiles."""
    out = df_window.copy()
    tz = ZoneInfo(ZONE_TIMEZONES[zone])

    now_ts = now_utc if now_utc is not None else pd.Timestamp.now("UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    future_cutoff = now_ts.ceil("h")

    obs_wind = (
        df_history["baltic_wind_mw"].dropna()
        if "baltic_wind_mw" in df_history.columns
        else pd.Series(dtype=float)
    )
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

    is_future = ts_utc >= future_cutoff
    is_positive = unscaled > 0.0
    is_peak_hour = daily_rank >= DAILY_PRICE_RANK_THRESHOLD
    wind_vals = out["baltic_wind_mw"].astype(float)
    is_low_wind = wind_vals < wind_max_mw

    spike_mask = is_future & is_positive & is_peak_hour & is_low_wind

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
