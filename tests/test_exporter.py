"""Tests for strict JSON exporters."""

import json

import numpy as np
import pandas as pd

from nordpool_predict_baltics.exporter import export_index, export_zone_predictions


def test_exporter_writes_strict_json_files(tmp_path):
    now_utc = pd.Timestamp("2026-10-10T10:15:00Z")
    ts = pd.date_range("2026-10-09T21:00:00Z", periods=30, freq="h", tz="UTC")
    df_win = pd.DataFrame(
        {
            "timestamp": ts,
            "predicted_ckwh": np.linspace(5.0, 15.0, len(ts)),
            "predicted_unscaled_ckwh": np.linspace(5.0, 14.0, len(ts)),
            "predicted_scaled_ckwh": [np.nan if i != 25 else 14.5 for i in range(len(ts))],
            "price_lv": [8.0 if i < 15 else np.nan for i in range(len(ts))],
            "spike_risk": [i == 25 for i in range(len(ts))],
            "volatile_likelihood": [0.42] * len(ts),
            "baltic_wind_mw": [320.5] * len(ts),
            "hydro_lv_mw": [410.0] * len(ts),
        }
    )

    metrics = {"holdout_30d_mae_ckwh": 1.23, "holdout_30d_r2": 0.78}
    export_zone_predictions(
        df_win,
        "lv",
        tmp_path,
        generated_at="2026-10-10T10:15:00Z",
        model_metrics=metrics,
        now_utc=now_utc,
    )
    export_index(
        tmp_path,
        generated_at="2026-10-10T10:15:00Z",
        zones=["lv"],
        zone_metrics={"lv": metrics},
        shared_metrics={"wind": {"mae_mw": 50.0}},
    )

    index_data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert index_data["unit"] == "c/kWh"
    assert index_data["vat_included"] is False
    assert index_data["zones"] == ["LV"]

    forecast = json.loads((tmp_path / "lv" / "forecast.json").read_text(encoding="utf-8"))
    assert forecast["zone"] == "LV"
    assert forecast["timezone"] == "Europe/Riga"
    assert len(forecast["hourly"]) == 30
    assert forecast["hourly"][20]["actual_ckwh"] is None
    assert forecast["hourly"][25]["spike_risk"] is True

    pred_arr = json.loads((tmp_path / "lv" / "prediction.json").read_text(encoding="utf-8"))
    assert len(pred_arr) == 30
    assert isinstance(pred_arr[0][0], int)

    scaled_arr = json.loads(
        (tmp_path / "lv" / "prediction_scaled.json").read_text(encoding="utf-8")
    )
    # Only future hours (>= 11:00 UTC on Oct 10)
    assert len(scaled_arr) > 0
    assert any(val is not None for _, val in scaled_arr)
    assert any(val is None for _, val in scaled_arr)

    avg_arr = json.loads((tmp_path / "lv" / "averages.json").read_text(encoding="utf-8"))
    assert len(avg_arr) == len(forecast["daily_averages"])
    assert "history" not in index_data["files"]["lv"]

    export_index(
        tmp_path,
        generated_at="2026-10-10T10:15:00Z",
        zones=["lv"],
        zone_metrics={"lv": metrics},
        shared_metrics={"wind": {"mae_mw": 50.0}},
        include_history=True,
    )
    index_with_history = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert index_with_history["files"]["lv"]["history"] == "lv/history.json"
    assert forecast["holidays"] == {}


def test_exporter_includes_zone_holidays_map(tmp_path):
    now_utc = pd.Timestamp("2026-12-23T12:00:00Z")
    ts = pd.date_range("2026-12-23T22:00:00Z", periods=72, freq="h", tz="UTC")
    df_win = pd.DataFrame(
        {
            "timestamp": ts,
            "predicted_ckwh": [10.0] * len(ts),
            "predicted_unscaled_ckwh": [10.0] * len(ts),
            "predicted_scaled_ckwh": [np.nan] * len(ts),
            "price_lv": [np.nan] * len(ts),
            "spike_risk": [False] * len(ts),
            "volatile_likelihood": [0.2] * len(ts),
            "baltic_wind_mw": [300.0] * len(ts),
            "hydro_lv_mw": [350.0] * len(ts),
        }
    )

    forecast = export_zone_predictions(
        df_win,
        "lv",
        tmp_path,
        generated_at="2026-12-23T12:00:00Z",
        model_metrics={},
        now_utc=now_utc,
    )
    assert "2026-12-24" in forecast["holidays"]
    assert "2026-12-25" in forecast["holidays"]
    assert "2026-12-26" in forecast["holidays"]
    assert "2026-12-23" not in forecast["holidays"]
