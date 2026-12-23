"""Tests for out-of-sample live prediction archiving and multi-horizon history reports."""

import json

import numpy as np
import pandas as pd
import pytest

from nordpool_predict_baltics.archive import (
    append_predictions_to_archive,
    build_zone_history_report,
    empty_archive,
    export_zone_history,
    extract_out_of_sample_predictions,
    load_prediction_archive,
    save_prediction_archive,
)


def test_extract_out_of_sample_predictions_prevents_leakage():
    issued_at = pd.Timestamp("2026-10-10T13:15:00Z")
    # 13:00 is past, 14:00-21:00 are future but already published (price_lv non-null),
    # 22:00+ are strictly out-of-sample (future and price_lv is NaN)
    ts = pd.date_range("2026-10-10T12:00:00Z", periods=16, freq="h", tz="UTC")
    prices = [10.0 if t <= pd.Timestamp("2026-10-10T21:00:00Z") else np.nan for t in ts]
    preds = [11.0 + i * 0.5 for i in range(len(ts))]
    preds[-1] = np.nan  # NaN prediction should also be excluded

    df_win = pd.DataFrame(
        {
            "timestamp": ts,
            "price_lv": prices,
            "predicted_ckwh": preds,
            "predicted_unscaled_ckwh": [p - 0.5 if pd.notna(p) else np.nan for p in preds],
            "spike_risk": [i == 12 for i in range(len(ts))],
            "volatile_likelihood": [0.35] * len(ts),
            "baltic_wind_mw": [250.0] * len(ts),
            "hydro_lv_mw": [300.0] * len(ts),
        }
    )

    extracted = extract_out_of_sample_predictions(df_win, "lv", issued_at)
    assert len(extracted) == 5
    assert extracted["target_timestamp"].min() == pd.Timestamp("2026-10-10T22:00:00Z")
    assert extracted["target_timestamp"].max() == pd.Timestamp("2026-10-11T02:00:00Z")
    assert (extracted["issued_at"] == pd.Timestamp("2026-10-10T13:15:00Z")).all()
    assert (extracted["zone"] == "lv").all()
    assert int(extracted["spike_risk"].sum()) == 1


def test_archive_append_dedup_prune_and_parquet_roundtrip(tmp_path):
    arch_path = tmp_path / "prediction_archive.parquet"
    assert load_prediction_archive(arch_path).empty

    now_utc = pd.Timestamp("2026-10-20T12:00:00Z")
    old_row = pd.DataFrame(
        {
            "issued_at": [pd.Timestamp("2025-10-01T01:15:00Z")],
            "zone": ["lv"],
            "target_timestamp": [pd.Timestamp("2025-10-08T01:00:00Z")],
            "predicted_ckwh": [9.0],
            "predicted_unscaled_ckwh": [9.0],
            "spike_risk": [False],
            "volatile_likelihood": [0.1],
            "baltic_wind_mw": [200.0],
            "hydro_lv_mw": [300.0],
        }
    )
    batch1 = pd.DataFrame(
        {
            "issued_at": [
                pd.Timestamp("2026-10-19T01:15:00Z"),
                pd.Timestamp("2026-10-19T07:15:00Z"),
            ],
            "zone": ["lv", "lv"],
            "target_timestamp": [
                pd.Timestamp("2026-10-26T00:00:00Z"),
                pd.Timestamp("2026-10-26T06:00:00Z"),
            ],
            "predicted_ckwh": [10.0, 12.0],
            "predicted_unscaled_ckwh": [10.0, 11.5],
            "spike_risk": [False, True],
            "volatile_likelihood": [0.2, 0.5],
            "baltic_wind_mw": [300.0, 180.0],
            "hydro_lv_mw": [350.0, 340.0],
        }
    )
    # Duplicate key with updated value should win (keep="last")
    batch2 = batch1.iloc[[0]].copy()
    batch2["predicted_ckwh"] = [10.75]

    merged = append_predictions_to_archive(empty_archive(), old_row, now_utc=now_utc)
    merged = append_predictions_to_archive(merged, batch1, retention_days=365, now_utc=now_utc)
    merged = append_predictions_to_archive(merged, batch2, retention_days=365, now_utc=now_utc)
    assert len(merged) == 2

    save_prediction_archive(merged, arch_path)
    loaded = load_prediction_archive(arch_path)
    assert len(loaded) == 2
    val = loaded.loc[
        loaded["target_timestamp"] == pd.Timestamp("2026-10-26T00:00:00Z"),
        "predicted_ckwh",
    ].iloc[0]
    assert val == pytest.approx(10.75)

    # Empty append preserves existing archive without warnings
    unchanged = append_predictions_to_archive(loaded, empty_archive(), now_utc=now_utc)
    assert len(unchanged) == 2


def test_build_and_export_history_multi_horizon_and_gaps(tmp_path):
    # Actual prices across 12 full days
    start = pd.Timestamp("2026-10-01T00:00:00Z")
    actual_ts = pd.date_range(start=start, periods=12 * 24, freq="h", tz="UTC")
    actual_prices = 10.0 + 2.0 * np.sin(np.arange(len(actual_ts)) / 6.0)
    df_actuals = pd.DataFrame({"timestamp": actual_ts, "price_lv": actual_prices})

    # Simulate 6-hourly archived runs (01:15, 07:15, 13:15, 19:15 UTC) across 11 days
    # Each run forecasts +13h..+192h (skipping one specific target hour to test gap handling)
    gap_ts = pd.Timestamp("2026-10-10T10:00:00Z")
    run_times = []
    for day in range(11):
        for hr in (1, 7, 13, 19):
            run_times.append(start + pd.Timedelta(days=day, hours=hr, minutes=15))

    rows = []
    actual_map = dict(zip(actual_ts, actual_prices))
    for issued_at in run_times:
        base_hr = issued_at.ceil("h")
        for lead in range(13, 193):
            t_ts = base_hr + pd.Timedelta(hours=lead - 1)
            if t_ts not in actual_map or t_ts == gap_ts:
                continue
            lead_exact = (t_ts - issued_at) / pd.Timedelta(hours=1)
            # Deterministic bias so MAE/RMSE/bias checks are exact: pred = actual + 1.5
            err = 1.5 if lead_exact >= 140 else 0.5
            rows.append(
                {
                    "issued_at": issued_at,
                    "zone": "lv",
                    "target_timestamp": t_ts,
                    "predicted_ckwh": float(actual_map[t_ts]) + err,
                    "predicted_unscaled_ckwh": float(actual_map[t_ts]) + err - 0.1,
                    "spike_risk": False,
                    "volatile_likelihood": 0.25,
                    "baltic_wind_mw": 310.0,
                    "hydro_lv_mw": 400.0,
                }
            )
    archive_df = pd.DataFrame(rows)

    now_utc = pd.Timestamp("2026-10-12T23:30:00Z")
    report = export_zone_history(
        archive_df,
        df_actuals,
        "lv",
        tmp_path,
        generated_at="2026-10-12T23:30:00Z",
        now_utc=now_utc,
        history_days=30,
    )

    out_file = tmp_path / "lv" / "history.json"
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["zone"] == "LV"
    assert loaded["timezone"] == "Europe/Riga"
    assert loaded["holidays"] == {}
    assert loaded["archive_summary"]["total_runs"] == len(run_times)

    for key in ("1d", "3d", "7d"):
        h = report["horizons"][key]
        assert h["metrics"]["evaluated_hours"] > 0
        assert h["metrics"]["avg_lead_hours"] is not None
        assert len(h["daily"]) >= 1

    # 7d horizon should verify exact bias/MAE/RMSE and preserve the missing gap hour
    h7 = report["horizons"]["7d"]
    assert h7["metrics"]["mae_ckwh"] == pytest.approx(1.5, abs=1e-4)
    assert h7["metrics"]["rmse_ckwh"] == pytest.approx(1.5, abs=1e-4)
    assert h7["metrics"]["bias_ckwh"] == pytest.approx(1.5, abs=1e-4)
    gap_rec = next(r for r in h7["hourly"] if r["timestamp"] == "2026-10-10T10:00:00Z")
    assert gap_rec["predicted_ckwh"] is None
    assert gap_rec["actual_ckwh"] is not None

    # 1d horizon should match continuous hours with bias=0.5
    h1 = report["horizons"]["1d"]
    assert h1["metrics"]["mae_ckwh"] == pytest.approx(0.5, abs=1e-4)
    assert h1["metrics"]["bias_ckwh"] == pytest.approx(0.5, abs=1e-4)

    # Confirm 00:00 UTC target hours are covered on 7d (no midnight gaps)
    midnight_7d = [r for r in h7["hourly"] if r["timestamp"].endswith("T00:00:00Z")]
    assert len(midnight_7d) >= 3
    assert all(r["predicted_ckwh"] is not None for r in midnight_7d)


def test_build_history_report_cold_start_empty_archive():
    now_utc = pd.Timestamp("2026-10-10T12:00:00Z")
    df_actuals = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-10-09T00:00:00Z", periods=24, freq="h", tz="UTC"),
            "price_ee": [8.5] * 24,
        }
    )
    report = build_zone_history_report(
        empty_archive(),
        df_actuals,
        "ee",
        generated_at="2026-10-10T12:00:00Z",
        now_utc=now_utc,
    )
    assert report["archive_summary"] == {
        "total_runs": 0,
        "first_issued_at": None,
        "latest_issued_at": None,
    }
    for key in ("1d", "3d", "7d"):
        assert report["horizons"][key]["metrics"]["evaluated_hours"] == 0
        assert report["horizons"][key]["hourly"] == []
        assert report["horizons"][key]["daily"] == []
        assert report["horizons"][key]["metrics"]["avg_lead_hours"] is None
    # Must serialize as strict JSON
    json.dumps(report, allow_nan=False)
