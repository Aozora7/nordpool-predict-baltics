"""Feature engineering and canonical feature column builders."""

import numpy as np
import pandas as pd

from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, REGIONAL_WIND_HUBS, ZONES


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time encodings and cross-station Baltic weather aggregates."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)

    out["year"] = ts.dt.year
    day_of_year = ts.dt.day_of_year
    day_of_week = ts.dt.day_of_week + 1
    hour = ts.dt.hour

    out["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    out["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    t_cols = [
        f"t_{st.station_id}"
        for st in BALTIC_WEATHER_STATIONS
        if f"t_{st.station_id}" in out.columns
    ]
    if t_cols:
        out["temp_mean"] = out[t_cols].mean(axis=1)
        out["temp_variance"] = out[t_cols].var(axis=1).fillna(0.0)
    else:
        out["temp_mean"] = np.nan
        out["temp_variance"] = np.nan

    ws100_cols = [
        f"ws100_{st.station_id}"
        for st in BALTIC_WEATHER_STATIONS
        if f"ws100_{st.station_id}" in out.columns
    ]
    if ws100_cols:
        out["baltic_ws100_mean"] = out[ws100_cols].mean(axis=1)
        out["baltic_ws100_std"] = out[ws100_cols].std(axis=1).fillna(0.0)
    else:
        out["baltic_ws100_mean"] = np.nan
        out["baltic_ws100_std"] = np.nan

    return out


def wind_feature_cols(df: pd.DataFrame) -> list[str]:
    """Feature columns for Baltic wind power generation sub-model."""
    ws10_cols = [f"ws10_{st.station_id}" for st in BALTIC_WEATHER_STATIONS]
    ws100_cols = [f"ws100_{st.station_id}" for st in BALTIC_WEATHER_STATIONS]
    t_cols = [f"t_{st.station_id}" for st in BALTIC_WEATHER_STATIONS]
    time_cols = ["year", "day_of_year_sin", "day_of_year_cos", "hour_sin", "hour_cos"]
    candidates = ws10_cols + ws100_cols + t_cols + time_cols
    return [c for c in candidates if c in df.columns]


def hydro_feature_cols(df: pd.DataFrame) -> list[str]:
    """Feature columns for Latvia Daugava run-of-river hydro generation sub-model."""
    candidates = [
        "river_daugava_m3s",
        "river_nemunas_m3s",
        "hydro_precip_5d_mean",
        "hydro_precip_5d_p10",
        "hydro_snow_mean",
        "hydro_snow_p10",
        "t_lv_riga",
        "t_lv_daugavpils",
        "year",
        "day_of_year_sin",
        "day_of_year_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "hour_sin",
        "hour_cos",
    ]
    return [c for c in candidates if c in df.columns]


def price_feature_cols(df: pd.DataFrame, zone: str) -> list[str]:
    """Feature columns for zone spot price XGBoost regressor."""
    if zone not in ZONES:
        raise ValueError(f"Unsupported zone: {zone}")

    base = [
        "year",
        "day_of_year_sin",
        "day_of_year_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "hour_sin",
        "hour_cos",
        "holiday_lv",
        "holiday_ee",
        "holiday_lt",
        "baltic_wind_mw",
        "hydro_lv_mw",
        "fi_nuclear_mw",
        "baltic_import_capacity_mw",
        "border_FI_EE",
        "border_SE4_LT",
        "river_daugava_m3s",
        "river_nemunas_m3s",
        "hydro_precip_5d_mean",
        "hydro_precip_5d_p10",
        "hydro_snow_mean",
        "hydro_snow_p10",
        "solar_sum",
        "solar_mean",
        "solar_std",
        "solar_min",
        "solar_max",
        f"solar_{zone}",
        "temp_mean",
        "temp_variance",
        "baltic_ws100_mean",
        "baltic_ws100_std",
    ]
    baltic_t = [f"t_{st.station_id}" for st in BALTIC_WEATHER_STATIONS]
    baltic_ws100 = [f"ws100_{st.station_id}" for st in BALTIC_WEATHER_STATIONS]
    regional_ws = [f"eu_ws_{h.point_id.removeprefix('eu_')}" for h in REGIONAL_WIND_HUBS]
    regional_t = [f"eu_t_{h.point_id.removeprefix('eu_')}" for h in REGIONAL_WIND_HUBS]

    combined = base + baltic_t + baltic_ws100 + regional_ws + regional_t
    seen: set[str] = set()
    ordered: list[str] = []
    for col in combined:
        if col in df.columns and col not in seen:
            seen.add(col)
            ordered.append(col)
    return ordered
