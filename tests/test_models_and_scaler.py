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

    # Hour 18 is future, top 25% of day, positive, low wind -> scaled by ~1.05
    assert bool(res.loc[18, "spike_risk"]) is True
    assert res.loc[18, "predicted_scaled_ckwh"] > 25.0
    assert res.loc[18, "predicted_scaled_ckwh"] <= 25.0 * 1.0501
    assert res.loc[18, "predicted_ckwh"] == res.loc[18, "predicted_scaled_ckwh"]


def test_scaler_volatility_gate_blocks_calm_days():
    now_utc = pd.Timestamp("2026-10-10T00:00:00Z")
    ts = pd.date_range("2026-10-10T00:00:00Z", periods=24, freq="h", tz="UTC")
    df_history = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01T00:00:00Z", periods=200, freq="h", tz="UTC"),
            "baltic_wind_mw": np.linspace(100.0, 1000.0, 200),
            "price_lv": np.linspace(0.0, 20.0, 200),
        }
    )

    preds = np.full(24, 5.0)
    preds[18] = 25.0
    base_win = pd.DataFrame(
        {
            "timestamp": ts,
            "baltic_wind_mw": np.full(24, 50.0),
            "predicted_unscaled_ckwh": preds,
        }
    )

    # Calm day (volatile_likelihood below 0.15) or missing NaN must not trigger scaling
    calm_win = base_win.copy()
    calm_win["volatile_likelihood"] = 0.05
    res_calm = apply_spike_risk_scaler(calm_win, df_history, "lv", now_utc=now_utc)
    assert int(res_calm["spike_risk"].sum()) == 0
    assert res_calm["predicted_scaled_ckwh"].isna().all()

    nan_win = base_win.copy()
    nan_win["volatile_likelihood"] = np.nan
    res_nan = apply_spike_risk_scaler(nan_win, df_history, "lv", now_utc=now_utc)
    assert int(res_nan["spike_risk"].sum()) == 0

    # Volatile day (volatile_likelihood >= 0.15) scales hour 18 up to 1.05x
    vol_win = base_win.copy()
    vol_win["volatile_likelihood"] = 0.25
    res_vol = apply_spike_risk_scaler(vol_win, df_history, "lv", now_utc=now_utc)
    assert bool(res_vol.loc[18, "spike_risk"]) is True
    assert res_vol.loc[18, "predicted_scaled_ckwh"] == 26.25
    assert res_vol.loc[18, "predicted_ckwh"] == 26.25


def test_scaler_guards_partial_days_price_gate_and_trailing_wind():
    now_utc = pd.Timestamp("2026-10-10T00:00:00Z")

    # Old wind (>365d ago) was low (100 MW), recent 365d wind is higher (500..1500 MW)
    old_ts = pd.date_range("2024-01-01T00:00:00Z", periods=200, freq="h", tz="UTC")
    recent_ts = pd.date_range("2026-06-01T00:00:00Z", periods=200, freq="h", tz="UTC")
    df_history = pd.DataFrame(
        {
            "timestamp": old_ts.append(recent_ts),
            "baltic_wind_mw": np.concatenate(
                [np.full(200, 100.0), np.linspace(500.0, 1500.0, 200)]
            ),
            # p60 of price_lv is ~12.0
            "price_lv": np.linspace(0.0, 20.0, 400),
        }
    )

    # Start from now_utc=2026-10-10T00:00Z -> 2026-10-10 local has 21 hours (>=12h),
    # followed by 2026-10-11 local with only 2 hours (<12h partial trailing day).
    ts_win = pd.date_range("2026-10-10T00:00:00Z", periods=23, freq="h", tz="UTC")
    # Recent q25 wind is ~750 MW, so 400 MW is low wind under trailing-365d (whereas it would NOT
    # be <q25 if the 2024 100 MW block dominated).
    # First 21h (2026-10-10 local): peak hour 18 has 10.0 (<p60=12.0) -> blocked by price gate.
    preds_low = np.full(23, 5.0)
    preds_low[18] = 10.0  # Top 25% of 2026-10-10, but below p60=12.0
    preds_low[21] = 25.0  # 2026-10-11 00:00 EEST (partial 2h local day!)
    preds_low[22] = 30.0  # 2026-10-11 01:00 EEST (partial 2h local day!)

    df_win = pd.DataFrame(
        {
            "timestamp": ts_win,
            "baltic_wind_mw": np.full(23, 400.0),
            "predicted_unscaled_ckwh": preds_low,
        }
    )
    res_low = apply_spike_risk_scaler(df_win, df_history, "lv", now_utc=now_utc)
    # Neither below-p60 peak nor the 2-hour partial day may trigger spike_risk
    assert int(res_low["spike_risk"].sum()) == 0

    # Now raise hour 18 above p60 (=12.0) -> should scale hour 18 via trailing-365d wind,
    # while still ignoring the 2-hour partial day (indices 21, 22).
    df_win_high = df_win.copy()
    df_win_high.loc[18, "predicted_unscaled_ckwh"] = 18.0
    res_high = apply_spike_risk_scaler(df_win_high, df_history, "lv", now_utc=now_utc)
    assert bool(res_high.loc[18, "spike_risk"]) is True
    assert res_high.loc[18, "predicted_scaled_ckwh"] > 18.0
    assert bool(res_high.loc[21, "spike_risk"]) is False
    assert bool(res_high.loc[22, "spike_risk"]) is False


def test_volatility_model_ignores_partial_days():
    # Build 25 full local days with identical zero price variance (500 MW wind), plus 1 partial
    # 2-hour day with extreme variance (50 MW wind). If partial days are ignored, y_train has
    # only 1 unique variance class -> constant probability across all rows.
    ts_full = pd.date_range("2026-01-01T00:00:00Z", periods=25 * 24, freq="h", tz="UTC")
    ts_partial = pd.date_range("2026-01-26T22:00:00Z", periods=2, freq="h", tz="UTC")
    # 22:00..23:00 UTC is 00:00..01:00 Europe/Riga on 2026-01-27 (only 2 hours!)
    ts = ts_full.append(ts_partial)
    prices = np.concatenate([np.full(len(ts_full), 10.0), np.array([0.0, 100.0])])
    wind = np.concatenate([np.full(len(ts_full), 500.0), np.full(2, 50.0)])

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "price_lv": prices,
            "baltic_wind_mw": wind,
            "hydro_lv_mw": 300.0,
            "fi_nuclear_mw": 4100.0,
            "baltic_import_capacity_mw": 1700.0,
            "solar_mean": 50.0,
            "temp_mean": 1.0,
            "holiday_lv": 0,
        }
    )
    probs = predict_daily_volatility(df, "lv")
    assert probs.nunique() == 1
