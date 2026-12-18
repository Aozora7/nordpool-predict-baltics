"""Tests for point-in-time backtest masking, evaluation, and HTML report rendering."""

import json

import numpy as np
import pandas as pd

from nordpool_predict_baltics.backtest import (
    mask_dataset_at_cutoff,
    run_backtest,
    write_backtest_json,
)
from nordpool_predict_baltics.backtest_viz import render_backtest_html
from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, REGIONAL_WIND_HUBS


def _make_synthetic_history(days: int = 45) -> tuple[pd.DataFrame, pd.Timestamp]:
    rng = np.random.default_rng(7)
    n_hours = days * 24
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    ts = pd.date_range(start=start, periods=n_hours, freq="h", tz="UTC")
    cutoff = ts[-7 * 24]

    df = pd.DataFrame({"timestamp": ts})
    hour = ts.hour.to_numpy()
    wind_speed = np.clip(6.0 + 3.0 * np.sin(np.arange(n_hours) / 14.0), 0.5, 20.0)
    temp = 3.0 + 4.0 * np.sin(2 * np.pi * hour / 24.0)

    for st in BALTIC_WEATHER_STATIONS:
        df[f"t_{st.station_id}"] = temp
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

    df["river_daugava_m3s"] = 420.0 + 40.0 * np.sin(np.arange(n_hours) / 96.0)
    df["river_nemunas_m3s"] = 310.0
    df["hydro_precip_5d_mean"] = 10.0
    df["hydro_precip_5d_p10"] = 5.0
    df["hydro_snow_mean"] = 0.02
    df["hydro_snow_p10"] = 0.0
    df["holiday_lv"] = 0
    df["holiday_ee"] = 0
    df["holiday_lt"] = 0

    is_post = ts >= cutoff
    df["fi_nuclear_mw"] = np.where(is_post, 9999.0, 4100.0)
    df["border_FI_EE"] = np.where(is_post, 222.0, 1000.0)
    df["border_SE4_LT"] = np.where(is_post, 111.0, 700.0)
    df["baltic_import_capacity_mw"] = np.where(is_post, 333.0, 1700.0)

    df["baltic_wind_mw"] = 200.0 + 45.0 * wind_speed
    df["hydro_lv_mw"] = 150.0 + 0.7 * df["river_daugava_m3s"]
    base_price = 16.0 - 0.015 * df["baltic_wind_mw"] + 2.0 * np.sin(2 * np.pi * hour / 24.0)
    df["price_lv"] = base_price + rng.normal(0, 0.4, n_hours)
    df["price_ee"] = base_price - 0.8 + rng.normal(0, 0.4, n_hours)
    df["price_lt"] = base_price + 0.8 + rng.normal(0, 0.4, n_hours)
    return df, cutoff


def test_mask_dataset_at_cutoff_prevents_leakage():
    df, cutoff = _make_synthetic_history(days=14)
    eval_end = cutoff + pd.Timedelta(days=7) - pd.Timedelta(hours=1)

    masked = mask_dataset_at_cutoff(df, cutoff, eval_end)
    post = masked["timestamp"] >= cutoff
    assert post.sum() == 7 * 24

    for col in ("price_lv", "price_ee", "price_lt", "baltic_wind_mw", "hydro_lv_mw"):
        assert masked.loc[post, col].isna().all()
        assert masked.loc[~post, col].notna().all()

    # Post-cutoff nuclear & import values must freeze at pre-cutoff levels (no 9999 / 333 leakage)
    assert (masked.loc[post, "fi_nuclear_mw"] == 4100.0).all()
    assert (masked.loc[post, "border_FI_EE"] == 1000.0).all()
    assert (masked.loc[post, "border_SE4_LT"] == 700.0).all()
    assert (masked.loc[post, "baltic_import_capacity_mw"] == 1700.0).all()


def test_run_backtest_and_render_html_synthetic(tmp_path):
    df, cutoff = _make_synthetic_history(days=45)
    report = run_backtest(
        df,
        cutoff,
        horizon_days=7,
        zones=("lv", "ee"),
        fetch_elering=False,
    )

    assert report["actuals_source"] == "Parquet cache"
    assert report["unit"] == "c/kWh"
    assert set(report["zones"].keys()) == {"lv", "ee"}

    for zone in ("lv", "ee"):
        z_rep = report["zones"][zone]
        assert z_rep["metrics"]["evaluated_hours"] == 7 * 24
        assert z_rep["metrics"]["mae_ckwh"] is not None
        assert len(z_rep["daily"]) >= 7
        assert len(z_rep["hourly"]) == 7 * 24

    json_path = write_backtest_json(report, tmp_path / "backtest_report.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["zones"]["lv"]["metrics"]["evaluated_hours"] == 7 * 24

    html_path = render_backtest_html(report, tmp_path / "backtest_report.html")
    html_text = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "REPORT =" in html_text
    assert '"LV"' in html_text
    assert '"EE"' in html_text
