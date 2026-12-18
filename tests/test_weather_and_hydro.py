"""Tests for Open-Meteo weather, solar, precip/snow proxies, and river discharge."""

import pandas as pd

from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, RIVER_STATIONS
from nordpool_predict_baltics.sources import hydrology, weather


def test_baltic_weather_batch_parsing_and_aggregates(monkeypatch):
    times = pd.date_range("2026-10-01T00:00:00Z", periods=6, freq="h")
    time_strs = [t.strftime("%Y-%m-%dT%H:%M") for t in times]

    def fake_get_json(session, url, *, params=None, **kwargs):
        # Return 9 station payloads; include negative irradiance to test clipping
        payloads = []
        for idx, _ in enumerate(BALTIC_WEATHER_STATIONS):
            payloads.append(
                {
                    "hourly": {
                        "time": time_strs,
                        "temperature_2m": [10.0 + idx] * 6,
                        "wind_speed_10m": [4.0] * 6,
                        "wind_speed_100m": [7.0 + idx * 0.5] * 6,
                        "global_tilted_irradiance": [
                            -5.0,
                            0.0,
                            100.0 * (idx + 1),
                            200.0,
                            50.0,
                            0.0,
                        ],
                        "precipitation": [0.5] * 6,
                        "snow_depth": [0.1 * idx] * 6,
                    }
                }
            )
        return payloads

    monkeypatch.setattr(weather, "get_json", fake_get_json)

    df = weather.fetch_baltic_weather("2026-10-01", "2026-10-01", include_forecast=True)
    assert len(df) == 6
    assert "t_lv_riga" in df.columns
    assert "ws100_lv_liepaja" in df.columns
    # Negative irradiance clipped to 0
    assert df.loc[0, "solar_sum"] == 0.0
    assert df.loc[0, "solar_min"] == 0.0
    assert df.loc[2, "solar_lv"] > 0.0
    # 6 hours of 0.5 mm/h = 3.0 mm cumulative rolling precip
    assert df.loc[5, "hydro_precip_5d_mean"] == 3.0
    assert df.loc[0, "hydro_snow_p10"] >= 0.0


def test_normalize_batch_payload_single_dict():
    items = weather._normalize_batch_payload({"hourly": {"time": []}})
    assert isinstance(items, list) and len(items) == 1


def test_river_discharge_daily_to_hourly_expansion(monkeypatch):
    def fake_get_json(session, url, *, params=None, **kwargs):
        return [
            {
                "daily": {
                    "time": ["2026-10-01", "2026-10-02"],
                    "river_discharge": [300.0, 324.0],
                }
            }
            for _ in RIVER_STATIONS
        ]

    monkeypatch.setattr(hydrology, "get_json", fake_get_json)

    df = hydrology.fetch_river_discharge("2026-10-01", "2026-10-02", include_forecast=False)
    # Two full days (00:00 day 1 through 23:00 day 2) = 48 hourly rows
    assert len(df) == 48
    assert df.loc[0, "river_daugava_m3s"] == 300.0
    # Midpoint at hour 12 should interpolate linearly between 300 and 324 -> 312.0
    assert df.loc[12, "river_daugava_m3s"] == 312.0
    assert df.loc[24, "river_daugava_m3s"] == 324.0
