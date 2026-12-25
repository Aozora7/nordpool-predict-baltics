"""Tests for Energy-Charts generation and JAO border flow fetchers."""

import pandas as pd
import pytest
import requests

from nordpool_predict_baltics.http_client import get_json
from nordpool_predict_baltics.sources import generation, imports


def test_energy_charts_generation_handles_missing_types_and_resamples(monkeypatch):
    ts0 = int(pd.Timestamp("2026-10-01T00:00:00Z").timestamp())
    ts0_15 = int(pd.Timestamp("2026-10-01T00:15:00Z").timestamp())

    def fake_get_json(session, url, *, params=None, **kwargs):
        country = params["country"]
        if country == "lv":
            return {
                "unix_seconds": [ts0, ts0_15],
                "production_types": [
                    {"name": "Wind onshore", "data": [100.0, 120.0]},
                    {"name": "Hydro Run-of-River", "data": [400.0, 420.0]},
                ],
            }
        if country == "ee":
            return {
                "unix_seconds": [ts0, ts0_15],
                "production_types": [{"name": "Wind onshore", "data": [200.0, 220.0]}],
            }
        if country == "lt":
            return {
                "unix_seconds": [ts0, ts0_15],
                "production_types": [{"name": "Wind onshore", "data": [300.0, 340.0]}],
            }
        # Simulate FI missing Nuclear key gracefully
        return {"unix_seconds": [ts0, ts0_15], "production_types": []}

    monkeypatch.setattr(generation, "get_json", fake_get_json)

    df = generation.fetch_generation("2026-10-01", "2026-10-01")
    assert len(df) == 1
    assert df.loc[0, "wind_lv_mw"] == 110.0
    assert df.loc[0, "wind_ee_mw"] == 210.0
    assert df.loc[0, "wind_lt_mw"] == 320.0
    assert df.loc[0, "baltic_wind_mw"] == 640.0
    assert df.loc[0, "hydro_lv_mw"] == 410.0
    assert pd.isna(df.loc[0, "fi_nuclear_mw"])


def test_energy_charts_skips_90d_fallback_for_short_windows(monkeypatch):
    calls: list[tuple[str, str, str]] = []

    def failing_get_json(session, url, *, params=None, **kwargs):
        calls.append((params["country"], params["start"], params["end"]))
        raise requests.HTTPError("503 Service Unavailable")

    monkeypatch.setattr(generation, "get_json", failing_get_json)
    monkeypatch.setattr(generation.time, "sleep", lambda _: None)

    # Short 7-day window: try once per country (4 calls), skipping redundant 90d fallback
    df_short = generation.fetch_generation("2026-10-01", "2026-10-08")
    assert df_short.empty
    assert len(calls) == 4

    # Long 120-day window: should attempt 1 full chunk + 2 sub-chunks (90d + 30d) per country = 12
    calls.clear()
    df_long = generation.fetch_generation("2026-06-01", "2026-09-28")
    assert df_long.empty
    assert len(calls) == 12


def test_jao_pre_launch_clamping_and_zero_glitch_ffill(monkeypatch):
    called_params = []

    def fake_get_json(session, url, *, params=None, **kwargs):
        called_params.append(params)
        return {
            "data": [
                {
                    "dateTimeUtc": "2024-10-29T00:00:00Z",
                    "border_FI_EE": 1000.0,
                    "border_SE4_LT": 700.0,
                },
                {
                    "dateTimeUtc": "2024-10-29T01:00:00Z",
                    "border_FI_EE": 0.0,
                    "border_SE4_LT": 0.0,
                },
            ]
        }

    monkeypatch.setattr(imports, "get_json", fake_get_json)

    # Start in 2023 -> should return empty without calling API if end is before 2024-10-29
    df_old = imports.fetch_jao_import_capacity(
        pd.Timestamp("2023-01-01T00:00:00Z"),
        pd.Timestamp("2024-10-01T00:00:00Z"),
    )
    assert df_old.empty
    assert len(called_params) == 0

    df_active = imports.fetch_jao_import_capacity(
        pd.Timestamp("2024-01-01T00:00:00Z"),
        pd.Timestamp("2024-10-29T02:00:00Z"),
    )
    assert called_params[0]["FromUtc"].startswith("2024-10-29")
    assert df_active.loc[0, "baltic_import_capacity_mw"] == 1700.0
    # Zero total capacity at hour 01:00 is replaced with previous non-zero 1700.0
    assert df_active.loc[1, "baltic_import_capacity_mw"] == 1700.0


def test_jao_uses_48h_windows(monkeypatch):
    windows = []

    def fake_get_json(session, url, *, params=None, **kwargs):
        windows.append((params["FromUtc"], params["ToUtc"]))
        return {"data": []}

    monkeypatch.setattr(imports, "get_json", fake_get_json)

    imports.fetch_jao_import_capacity(
        pd.Timestamp("2024-10-29T00:00:00Z"),
        pd.Timestamp("2024-11-02T23:00:00Z"),
    )
    assert len(windows) == 3
    assert windows[0] == ("2024-10-29T00:00:00.000Z", "2024-10-31T00:00:00.000Z")
    assert windows[1] == ("2024-10-31T00:00:00.000Z", "2024-11-02T00:00:00.000Z")
    assert windows[2] == ("2024-11-02T00:00:00.000Z", "2024-11-03T00:00:00.000Z")


def test_http_client_does_not_retry_400():
    calls = 0

    class FakeResp:
        status_code = 400
        headers = {}

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error", response=self)

    class FakeSession:
        def get(self, url, params=None, timeout=30.0):
            nonlocal calls
            calls += 1
            return FakeResp()

    with pytest.raises(requests.HTTPError):
        get_json(FakeSession(), "https://example.com/api", max_retries=4)
    assert calls == 1
