"""End-to-end synthetic tests for features, Stage 1-3 XGBoost models, and spike scaler."""

import numpy as np
import pandas as pd

from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, REGIONAL_WIND_HUBS
from nordpool_predict_baltics.features import add_derived_features
from nordpool_predict_baltics.models.hydro_model import predict_missing_lv_hydro
from nordpool_predict_baltics.models.price_model import train_and_predict_zone_prices
from nordpool_predict_baltics.models.scaler import apply_spike_risk_scaler
from nordpool_predict_baltics.models.volatility_model import predict_daily_volatility
from nordpool_predict_baltics.models.wind_model import predict_missing_baltic_wind


def _build_synthetic_dataset(days: int = 60) -> tuple[pd.DataFrame, pd.Timestamp]:
    rng = np.random.default_rng(42)
    n_hours = days * 24
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    ts = pd.date_range(start=start, periods=n_hours, freq="h", tz="UTC")
    now_utc = ts[-48]  # Last 48 hours act as future forecast horizon

    df = pd.DataFrame({"timestamp": ts})
    hour = ts.hour.to_numpy()

    wind_speed = 6.0 + 3.0 * np.sin(np.arange(n_hours) / 18.0) + rng.normal(0, 0.5, n_hours)
    wind_speed = np.clip(wind_speed, 0.5, 20.0)
    temp = 2.0 + 5.0 * np.sin(2 * np.pi * hour / 24.0) + rng.normal(0, 0.5, n_hours)

    for st in BALTIC_WEATHER_STATIONS:
        df[f"t_{st.station_id}"] = temp + rng.normal(0, 0.3, n_hours)
        df[f"ws10_{st.station_id}"] = wind_speed * 0.7
        df[f"ws100_{st.station_id}"] = wind_speed

    for hub in REGIONAL_WIND_HUBS:
        key = hub.point_id.removeprefix("eu_")
        df[f"eu_ws_{key}"] = wind_speed * 1.1
        df[f"eu_t_{key}"] = temp

    df["solar_sum"] = np.clip(np.sin(2 * np.pi * (hour - 6) / 24.0), 0, 1) * 900.0
    df["solar_mean"] = df["solar_sum"] / 9.0
    df["solar_std"] = 10.0
    df["solar_min"] = 0.0
    df["solar_max"] = df["solar_mean"] * 1.2
    df["solar_lv"] = df["solar_mean"]
    df["solar_ee"] = df["solar_mean"]
    df["solar_lt"] = df["solar_mean"]

    df["river_daugava_m3s"] = 400.0 + 50.0 * np.sin(np.arange(n_hours) / 120.0)
    df["river_nemunas_m3s"] = 300.0
    df["hydro_precip_5d_mean"] = 12.0
    df["hydro_precip_5d_p10"] = 6.0
    df["hydro_snow_mean"] = 0.05
    df["hydro_snow_p10"] = 0.0
    df["fi_nuclear_mw"] = 4200.0
    df["border_FI_EE"] = 1000.0
    df["border_SE4_LT"] = 700.0
    df["baltic_import_capacity_mw"] = 1700.0
    df["holiday_lv"] = 0
    df["holiday_ee"] = 0
    df["holiday_lt"] = 0

    is_past = ts < now_utc
    df["baltic_wind_mw"] = np.where(is_past, 200.0 + 40.0 * wind_speed, np.nan)
    df["hydro_lv_mw"] = np.where(is_past, 150.0 + 0.8 * df["river_daugava_m3s"], np.nan)

    base_price = 18.0 - 0.02 * (200.0 + 40.0 * wind_speed) + 2.5 * np.sin(2 * np.pi * hour / 24.0)
    df["price_lv"] = np.where(is_past, base_price + rng.normal(0, 0.5, n_hours), np.nan)
    return df, now_utc


def test_full_modeling_pipeline_synthetic():
    df, now_utc = _build_synthetic_dataset(days=45)
    df = add_derived_features(df)

    df, wind_metrics = predict_missing_baltic_wind(df)
    assert wind_metrics["filled_rows"] == 48
    assert df["baltic_wind_mw"].isna().sum() == 0

    df, hydro_metrics = predict_missing_lv_hydro(df)
    assert hydro_metrics["filled_rows"] == 48
    assert df["hydro_lv_mw"].isna().sum() == 0

    df["volatile_likelihood"] = predict_daily_volatility(df, "lv")
    assert df["volatile_likelihood"].between(0.0, 1.0).all()

    df_window = df[df["timestamp"] >= now_utc - pd.Timedelta(days=1)].copy()
    preds, price_metrics = train_and_predict_zone_prices(df, df_window, "lv")
    assert price_metrics["train_rows"] > 500
    assert preds.notna().all()

    df_window["predicted_unscaled_ckwh"] = preds
    scaled = apply_spike_risk_scaler(df_window, df, "lv", now_utc=now_utc)
    assert "predicted_ckwh" in scaled.columns
    assert "predicted_scaled_ckwh" in scaled.columns
    assert scaled["predicted_ckwh"].notna().all()


def test_scaler_never_scales_past_or_negative_prices():
    now_utc = pd.Timestamp("2026-10-10T12:00:00Z")
    ts = pd.date_range("2026-10-10T00:00:00Z", periods=24, freq="h", tz="UTC")
    df_history = pd.DataFrame({"baltic_wind_mw": np.linspace(100.0, 1000.0, 100)})
    df_window = pd.DataFrame(
        {
            "timestamp": ts,
            "baltic_wind_mw": [50.0] * 24,  # Below 5th percentile -> max multiplier when triggered
            # Past hours (0..11), negative future peak (hour 23), positive future peak (hour 18)
            "predicted_unscaled_ckwh": [10.0] * 12 + [1.0] * 6 + [25.0] + [1.0] * 4 + [-5.0],
        }
    )
    # Give hour 23 a negative price; give hour 18 highest positive price
    res = apply_spike_risk_scaler(df_window, df_history, "lv", now_utc=now_utc)

    # Past hours must never be scaled
    assert res.loc[res["timestamp"] < now_utc, "spike_risk"].sum() == 0
    assert res.loc[res["timestamp"] < now_utc, "predicted_scaled_ckwh"].isna().all()

    # Negative future price must never be scaled
    assert bool(res.loc[23, "spike_risk"]) is False

    # Hour 18 is future, top 25% of day, positive, low wind -> scaled by ~1.35
    assert bool(res.loc[18, "spike_risk"]) is True
    assert res.loc[18, "predicted_scaled_ckwh"] > 25.0
    assert res.loc[18, "predicted_ckwh"] == res.loc[18, "predicted_scaled_ckwh"]
