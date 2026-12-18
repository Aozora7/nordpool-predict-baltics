"""Feature engineering and canonical feature column builders."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, REGIONAL_WIND_HUBS, ZONES

BALTIC_LOCAL_TZ = ZoneInfo("Europe/Riga")
NORDIC_TEMP_COLS = ("eu_t_fi_vaasa", "eu_t_fi_south", "eu_t_se_north", "eu_t_se_south")
NORDIC_WS_COLS = ("eu_ws_fi_vaasa", "eu_ws_fi_south", "eu_ws_se_north", "eu_ws_se_south")
CONTINENTAL_WS_COLS = ("eu_ws_dk_west", "eu_ws_de_north", "eu_ws_pl_north")
GENERATION_DERIVED_COLS = (
    "baltic_wind_mw_roll24h",
    "baltic_renewable_mw",
    "dunkelflaute_idx",
    "regional_dunkelflaute_idx",
)


def _sorted_rolling_apply(df: pd.DataFrame, fn) -> pd.DataFrame:
    """Run causal rolling operations on timestamp-sorted rows while preserving original index."""
    if "timestamp" not in df.columns or df.empty:
        return df
    orig_index = df.index
    order = pd.to_datetime(df["timestamp"], utc=True).argsort(kind="mergesort")
    sorted_df = df.iloc[order].copy()
    sorted_df = fn(sorted_df)
    return sorted_df.loc[orig_index]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time encodings, Baltic local-time features, and weather aggregates."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    ts_local = ts.dt.tz_convert(BALTIC_LOCAL_TZ)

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

    hr_local = ts_local.dt.hour.astype(float)
    dow_local = ts_local.dt.day_of_week + 1
    out["hour_local"] = hr_local
    out["hour_local_sin"] = np.sin(2 * np.pi * hr_local / 24.0)
    out["hour_local_cos"] = np.cos(2 * np.pi * hr_local / 24.0)
    out["dow_local_sin"] = np.sin(2 * np.pi * dow_local / 7.0)
    out["dow_local_cos"] = np.cos(2 * np.pi * dow_local / 7.0)
    out["is_weekend"] = (ts_local.dt.day_of_week >= 5).astype(float)

    t_cols = [
        f"t_{st.station_id}"
        for st in BALTIC_WEATHER_STATIONS
        if f"t_{st.station_id}" in out.columns
    ]
    if t_cols:
        out["temp_mean"] = out[t_cols].mean(axis=1)
        out["temp_variance"] = out[t_cols].var(axis=1).fillna(0.0)
        out["baltic_temp_min"] = out[t_cols].min(axis=1)
    else:
        out["temp_mean"] = np.nan
        out["temp_variance"] = np.nan
        out["baltic_temp_min"] = np.nan

    nordic_t_cols = [c for c in NORDIC_TEMP_COLS if c in out.columns]
    out["nordic_temp_mean"] = out[nordic_t_cols].mean(axis=1) if nordic_t_cols else np.nan
    out["baltic_hdd"] = (15.0 - out["temp_mean"]).clip(lower=0.0)
    out["nordic_hdd"] = (15.0 - out["nordic_temp_mean"]).clip(lower=0.0)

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

    nordic_ws_cols = [c for c in NORDIC_WS_COLS if c in out.columns]
    cont_ws_cols = [c for c in CONTINENTAL_WS_COLS if c in out.columns]
    all_reg_ws_cols = nordic_ws_cols + cont_ws_cols
    out["nordic_ws_mean"] = out[nordic_ws_cols].mean(axis=1) if nordic_ws_cols else np.nan
    out["continental_ws_mean"] = out[cont_ws_cols].mean(axis=1) if cont_ws_cols else np.nan
    out["regional_ws_mean"] = out[all_reg_ws_cols].mean(axis=1) if all_reg_ws_cols else np.nan

    def _causal_weather_roll(sorted_df: pd.DataFrame) -> pd.DataFrame:
        sorted_df["temp_mean_roll72h"] = (
            sorted_df["temp_mean"].rolling(72, min_periods=12).mean()
        )
        sorted_df["nordic_temp_roll72h"] = (
            sorted_df["nordic_temp_mean"].rolling(72, min_periods=12).mean()
        )
        sorted_df["regional_ws_roll24h"] = (
            sorted_df["regional_ws_mean"].rolling(24, min_periods=6).mean()
        )
        if "solar_mean" in sorted_df.columns:
            sorted_df["solar_ramp_3h"] = sorted_df["solar_mean"] - sorted_df["solar_mean"].shift(3)
        return sorted_df

    return _sorted_rolling_apply(out, _causal_weather_roll)


def add_generation_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal post-Stage-1 generation persistence and Dunkelflaute features."""
    out = df.copy()

    def _causal_gen_roll(sorted_df: pd.DataFrame) -> pd.DataFrame:
        if "baltic_wind_mw" in sorted_df.columns:
            sorted_df["baltic_wind_mw_roll24h"] = (
                sorted_df["baltic_wind_mw"].rolling(24, min_periods=6).mean()
            )
            if "hydro_lv_mw" in sorted_df.columns:
                sorted_df["baltic_renewable_mw"] = (
                    sorted_df["baltic_wind_mw"].fillna(0.0)
                    + sorted_df["hydro_lv_mw"].fillna(0.0)
                )
            if "baltic_hdd" in sorted_df.columns:
                sorted_df["dunkelflaute_idx"] = sorted_df["baltic_hdd"] / (
                    sorted_df["baltic_wind_mw"].fillna(0.0) + 150.0
                )
        if "nordic_hdd" in sorted_df.columns and "regional_ws_mean" in sorted_df.columns:
            sorted_df["regional_dunkelflaute_idx"] = sorted_df["nordic_hdd"] / (
                sorted_df["regional_ws_mean"].fillna(0.0) + 2.0
            )
        return sorted_df

    return _sorted_rolling_apply(out, _causal_gen_roll)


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
        "hour_local",
        "hour_local_sin",
        "hour_local_cos",
        "dow_local_sin",
        "dow_local_cos",
        "is_weekend",
        "holiday_lv",
        "holiday_ee",
        "holiday_lt",
        "baltic_wind_mw",
        "baltic_wind_mw_roll24h",
        "hydro_lv_mw",
        "baltic_renewable_mw",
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
        "solar_ramp_3h",
        "temp_mean",
        "temp_variance",
        "baltic_temp_min",
        "nordic_temp_mean",
        "baltic_hdd",
        "nordic_hdd",
        "temp_mean_roll72h",
        "nordic_temp_roll72h",
        "baltic_ws100_mean",
        "baltic_ws100_std",
        "nordic_ws_mean",
        "continental_ws_mean",
        "regional_ws_mean",
        "regional_ws_roll24h",
        "dunkelflaute_idx",
        "regional_dunkelflaute_idx",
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
