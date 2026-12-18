"""Open-Meteo Flood API fetcher for Daugava and Nemunas river discharge."""

import logging
from datetime import date, timedelta

import pandas as pd
import requests

from nordpool_predict_baltics.config import RIVER_STATIONS
from nordpool_predict_baltics.http_client import build_session, get_json
from nordpool_predict_baltics.sources import to_utc_hourly_ns

logger = logging.getLogger(__name__)

OPEN_METEO_FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"


def _parse_flood_payload(items: list[dict] | dict, stations=RIVER_STATIONS) -> pd.DataFrame:
    payload_list = items if isinstance(items, list) else [items]
    if len(payload_list) != len(stations):
        raise ValueError(f"Expected {len(stations)} river payloads, got {len(payload_list)}")

    merged: pd.DataFrame | None = None
    for st, item in zip(stations, payload_list):
        daily = item.get("daily") or {}
        times = daily.get("time") or []
        vals = daily.get("river_discharge") or []
        if not times:
            continue
        col = f"{st.point_id}_m3s"
        df_st = pd.DataFrame(
            {
                "timestamp": to_utc_hourly_ns(pd.to_datetime(times, utc=True)),
                col: pd.to_numeric(vals, errors="coerce"),
            }
        )
        merged = df_st if merged is None else pd.merge(merged, df_st, on="timestamp", how="outer")

    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("timestamp").reset_index(drop=True)


def fetch_river_discharge(
    start_date: str | date,
    end_date: str | date,
    *,
    include_forecast: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch daily GloFAS river discharge (m³/s) and interpolate to hourly UTC."""
    sess = session or build_session()
    start_d = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()
    today_utc = pd.Timestamp.now("UTC").date()
    hist_cap = today_utc - timedelta(days=2)

    lat_str = ",".join(str(s.latitude) for s in RIVER_STATIONS)
    lon_str = ",".join(str(s.longitude) for s in RIVER_STATIONS)

    frames: list[pd.DataFrame] = []
    if start_d <= hist_cap:
        hist_end = min(end_d, hist_cap)
        payload = get_json(
            sess,
            OPEN_METEO_FLOOD_URL,
            params={
                "latitude": lat_str,
                "longitude": lon_str,
                "daily": "river_discharge",
                "start_date": start_d.strftime("%Y-%m-%d"),
                "end_date": hist_end.strftime("%Y-%m-%d"),
            },
            timeout=45.0,
        )
        df_hist = _parse_flood_payload(payload)
        if not df_hist.empty:
            frames.append(df_hist)

    if include_forecast or end_d > hist_cap:
        payload_fc = get_json(
            sess,
            OPEN_METEO_FLOOD_URL,
            params={
                "latitude": lat_str,
                "longitude": lon_str,
                "daily": "river_discharge",
                "past_days": 7,
                "forecast_days": 10,
            },
            timeout=45.0,
        )
        df_fc = _parse_flood_payload(payload_fc)
        if not df_fc.empty:
            frames.append(df_fc)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "river_daugava_m3s", "river_nemunas_m3s"])

    if len(frames) == 1:
        daily = frames[0].copy()
    else:
        daily = (
            frames[0]
            .set_index("timestamp")
            .combine_first(frames[1].set_index("timestamp"))
            .reset_index()
        )

    daily = daily.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    # Extend last day through hour 23 so resampling covers the full final forecast day
    last_ts = daily["timestamp"].max()
    last_day_end = last_ts + pd.Timedelta(hours=23)
    hourly_index = pd.date_range(
        start=daily["timestamp"].min(), end=last_day_end, freq="h", tz="UTC"
    )
    hourly = daily.set_index("timestamp").reindex(hourly_index)
    hourly = hourly.interpolate(method="linear").ffill().bfill().reset_index()
    hourly = hourly.rename(columns={"index": "timestamp"})
    hourly["timestamp"] = to_utc_hourly_ns(hourly["timestamp"])
    logger.info("River discharge: fetched %d hourly rows", len(hourly))
    return hourly
