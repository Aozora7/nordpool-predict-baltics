"""Tests for spot price fetchers (Elering primary and Energy-Charts fallback)."""

import pandas as pd

from nordpool_predict_baltics.sources import prices


def test_elering_15min_resampling_and_ckwh_conversion(monkeypatch):
    # Two 15-min intervals in hour 00:00 and one in hour 01:00
    ts0 = int(pd.Timestamp("2026-10-01T00:00:00Z").timestamp())
    ts0_15 = int(pd.Timestamp("2026-10-01T00:15:00Z").timestamp())
    ts1 = int(pd.Timestamp("2026-10-01T01:00:00Z").timestamp())

    def fake_get_json(session, url, *, params=None, **kwargs):
        return {
            "success": True,
            "data": {
                "lv": [
                    {"timestamp": ts0, "price": 100.0},
                    {"timestamp": ts0_15, "price": 140.0},
                    {"timestamp": ts1, "price": 80.0},
                ],
                "ee": [
                    {"timestamp": ts0, "price": 90.0},
                    {"timestamp": ts1, "price": 70.0},
                ],
                "lt": [
                    {"timestamp": ts0, "price": 110.0},
                    {"timestamp": ts1, "price": 85.0},
                ],
            },
        }

    monkeypatch.setattr(prices, "get_json", fake_get_json)

    df = prices.fetch_spot_prices(
        pd.Timestamp("2026-10-01T00:00:00Z"),
        pd.Timestamp("2026-10-01T02:00:00Z"),
    )
    assert len(df) == 2
    assert list(df.columns) == ["timestamp", "price_lv", "price_ee", "price_lt"]
    # (100 + 140) / 2 = 120 EUR/MWh = 12.0 c/kWh
    assert df.loc[0, "price_lv"] == 12.0
    assert df.loc[1, "price_lv"] == 8.0
    assert df.loc[0, "price_ee"] == 9.0
    assert df.loc[0, "price_lt"] == 11.0


def test_spot_prices_energy_charts_fallback(monkeypatch):
    ts0 = int(pd.Timestamp("2026-10-01T00:00:00Z").timestamp())

    def fake_get_json(session, url, *, params=None, **kwargs):
        if "elering" in url:
            raise RuntimeError("Elering outage")
        bzn = params["bzn"]
        val = {"LV": 150.0, "EE": 120.0, "LT": 160.0}[bzn]
        return {"unix_seconds": [ts0], "price": [val]}

    monkeypatch.setattr(prices, "get_json", fake_get_json)

    df = prices.fetch_spot_prices(
        pd.Timestamp("2026-10-01T00:00:00Z"),
        pd.Timestamp("2026-10-01T01:00:00Z"),
    )
    assert len(df) == 1
    assert df.loc[0, "price_lv"] == 15.0
    assert df.loc[0, "price_ee"] == 12.0
    assert df.loc[0, "price_lt"] == 16.0
