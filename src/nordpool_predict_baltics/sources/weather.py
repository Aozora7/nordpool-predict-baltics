"""Open-Meteo weather archive and forecast fetchers for Baltic stations and regional hubs."""

import logging
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from nordpool_predict_baltics.config import BALTIC_WEATHER_STATIONS, REGIONAL_WIND_HUBS, ZONES
from nordpool_predict_baltics.http_client import build_session, get_json
from nordpool_predict_baltics.sources import to_utc_hourly_ns

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

BALTIC_HOURLY_VARS = (
    "temperature_2m,wind_speed_10m,wind_speed_100m,"
    "global_tilted_irradiance,precipitation,snow_depth"
)
REGIONAL_HOURLY_VARS = "wind_speed_100m,temperature_2m"


def _normalize_batch_payload(payload: dict | list) -> list[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return [payload]
    raise ValueError(f"Unexpected Open-Meteo response type: {type(payload)}")


def _combine_archive_and_forecast(
    archive_df: pd.DataFrame | None,
    forecast_df: pd.DataFrame | None,
) -> pd.DataFrame:
    frames = [df for df in (archive_df, forecast_df) if df is not None and not df.empty]
    if not frames:
        raise ValueError("Both Open-Meteo archive and forecast returned empty DataFrames")

    if len(frames) == 1:
        combined = frames[0].copy()
    else:
        # Prefer archive values for older dates; fill gaps and recent/future hours from forecast
        a = frames[0].set_index("timestamp")
        f = frames[1].set_index("timestamp")
        combined = a.combine_first(f).reset_index()

    combined = combined.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    combined = combined.set_index("timestamp").resample("h").mean()
    combined = combined.interpolate(method="linear", limit=24).ffill().bfill().reset_index()
    combined["timestamp"] = to_utc_hourly_ns(combined["timestamp"])
    return combined


def _parse_baltic_payload(
    items: list[dict],
    stations=BALTIC_WEATHER_STATIONS,
) -> pd.DataFrame:
    if len(items) != len(stations):
        raise ValueError(f"Expected {len(stations)} station payloads, got {len(items)}")

    merged: pd.DataFrame | None = None
    for st, item in zip(stations, items):
        hourly = item.get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            continue
        df_st = pd.DataFrame(
            {
                "timestamp": to_utc_hourly_ns(pd.to_datetime(times, utc=True)),
                f"t_{st.station_id}": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
                f"ws10_{st.station_id}": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
                f"ws100_{st.station_id}": pd.to_numeric(hourly["wind_speed_100m"], errors="coerce"),
                f"_irr_{st.station_id}": np.clip(
                    pd.to_numeric(hourly["global_tilted_irradiance"], errors="coerce"),
                    0.0,
                    None,
                ),
                f"_precip_{st.station_id}": np.clip(
                    pd.to_numeric(hourly["precipitation"], errors="coerce"),
                    0.0,
                    None,
                ),
                f"_snow_{st.station_id}": np.clip(
                    pd.to_numeric(hourly["snow_depth"], errors="coerce"),
                    0.0,
                    None,
                ),
            }
        )
        merged = df_st if merged is None else pd.merge(merged, df_st, on="timestamp", how="outer")

    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("timestamp").reset_index(drop=True)


def _derive_baltic_aggregates(df: pd.DataFrame, stations=BALTIC_WEATHER_STATIONS) -> pd.DataFrame:
    out = df.copy()
    irr_cols = [f"_irr_{s.station_id}" for s in stations if f"_irr_{s.station_id}" in out.columns]
    precip_cols = [
        f"_precip_{s.station_id}" for s in stations if f"_precip_{s.station_id}" in out.columns
    ]
    snow_cols = [
        f"_snow_{s.station_id}" for s in stations if f"_snow_{s.station_id}" in out.columns
    ]

    if irr_cols:
        irr_mat = out[irr_cols]
        out["solar_sum"] = irr_mat.sum(axis=1)
        out["solar_mean"] = irr_mat.mean(axis=1)
        out["solar_std"] = irr_mat.std(axis=1).fillna(0.0)
        out["solar_min"] = irr_mat.min(axis=1)
        out["solar_max"] = irr_mat.max(axis=1)
        for zone in ZONES:
            z_cols = [
                f"_irr_{s.station_id}"
                for s in stations
                if s.zone == zone and f"_irr_{s.station_id}" in out.columns
            ]
            if z_cols:
                out[f"solar_{zone}"] = out[z_cols].mean(axis=1)

    if precip_cols:
        rolling_5d = out[precip_cols].rolling(window=120, min_periods=1).sum()
        out["hydro_precip_5d_mean"] = rolling_5d.mean(axis=1)
        out["hydro_precip_5d_p10"] = np.nanpercentile(rolling_5d.to_numpy(dtype=float), 10, axis=1)

    if snow_cols:
        snow_arr = out[snow_cols].to_numpy(dtype=float)
        out["hydro_snow_mean"] = np.nanmean(snow_arr, axis=1)
        out["hydro_snow_p10"] = np.nanpercentile(snow_arr, 10, axis=1)

    temp_cols = irr_cols + precip_cols + snow_cols
    return out.drop(columns=temp_cols)


def fetch_baltic_weather(
    start_date: str | date,
    end_date: str | date,
    *,
    include_forecast: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch Baltic station weather, solar irradiance, and precip/snow hydrology features."""
    sess = session or build_session()
    start_d = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()
    today_utc = pd.Timestamp.now("UTC").date()
    archive_cap = today_utc - timedelta(days=3)

    lat_str = ",".join(str(s.latitude) for s in BALTIC_WEATHER_STATIONS)
    lon_str = ",".join(str(s.longitude) for s in BALTIC_WEATHER_STATIONS)

    archive_frames: list[pd.DataFrame] = []
    if start_d <= archive_cap:
        arch_end = min(end_d, archive_cap)
        cur = start_d
        chunk_idx = 0
        while cur <= arch_end:
            c_end = min(cur + timedelta(days=364), arch_end)
            if chunk_idx > 0:
                time.sleep(0.5)
            chunk_idx += 1
            payload = get_json(
                sess,
                OPEN_METEO_ARCHIVE_URL,
                params={
                    "latitude": lat_str,
                    "longitude": lon_str,
                    "start_date": cur.strftime("%Y-%m-%d"),
                    "end_date": c_end.strftime("%Y-%m-%d"),
                    "hourly": BALTIC_HOURLY_VARS,
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=45.0,
            )
            df_chunk = _parse_baltic_payload(_normalize_batch_payload(payload))
            if not df_chunk.empty:
                archive_frames.append(df_chunk)
            cur = c_end + timedelta(days=1)

    archive_df = pd.concat(archive_frames, ignore_index=True) if archive_frames else None
    if archive_df is not None:
        archive_df = archive_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    forecast_df: pd.DataFrame | None = None
    if include_forecast or end_d > archive_cap:
        payload_fc = get_json(
            sess,
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat_str,
                "longitude": lon_str,
                "hourly": BALTIC_HOURLY_VARS,
                "wind_speed_unit": "ms",
                "timezone": "UTC",
                "past_days": 7,
                "forecast_days": 10,
            },
            timeout=45.0,
        )
        forecast_df = _parse_baltic_payload(_normalize_batch_payload(payload_fc))

    combined = _combine_archive_and_forecast(archive_df, forecast_df)
    result = _derive_baltic_aggregates(combined)
    logger.info("Baltic weather: fetched %d hourly rows", len(result))
    return result


def _parse_regional_payload(
    items: list[dict],
    hubs=REGIONAL_WIND_HUBS,
) -> pd.DataFrame:
    if len(items) != len(hubs):
        raise ValueError(f"Expected {len(hubs)} regional hub payloads, got {len(items)}")

    merged: pd.DataFrame | None = None
    for hub, item in zip(hubs, items):
        hourly = item.get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            continue
        df_hub = pd.DataFrame(
            {
                "timestamp": to_utc_hourly_ns(pd.to_datetime(times, utc=True)),
                f"eu_ws_{hub.point_id.removeprefix('eu_')}": pd.to_numeric(
                    hourly["wind_speed_100m"], errors="coerce"
                ),
                f"eu_t_{hub.point_id.removeprefix('eu_')}": pd.to_numeric(
                    hourly["temperature_2m"], errors="coerce"
                ),
            }
        )
        merged = df_hub if merged is None else pd.merge(merged, df_hub, on="timestamp", how="outer")

    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("timestamp").reset_index(drop=True)


def fetch_regional_wind_and_temp(
    start_date: str | date,
    end_date: str | date,
    *,
    include_forecast: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch 100m wind speed and 2m temperature for Nordic/EU neighbor hubs."""
    sess = session or build_session()
    start_d = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()
    today_utc = pd.Timestamp.now("UTC").date()
    archive_cap = today_utc - timedelta(days=3)

    lat_str = ",".join(str(h.latitude) for h in REGIONAL_WIND_HUBS)
    lon_str = ",".join(str(h.longitude) for h in REGIONAL_WIND_HUBS)

    archive_frames: list[pd.DataFrame] = []
    if start_d <= archive_cap:
        arch_end = min(end_d, archive_cap)
        cur = start_d
        chunk_idx = 0
        while cur <= arch_end:
            c_end = min(cur + timedelta(days=364), arch_end)
            if chunk_idx > 0:
                time.sleep(0.5)
            chunk_idx += 1
            payload = get_json(
                sess,
                OPEN_METEO_ARCHIVE_URL,
                params={
                    "latitude": lat_str,
                    "longitude": lon_str,
                    "start_date": cur.strftime("%Y-%m-%d"),
                    "end_date": c_end.strftime("%Y-%m-%d"),
                    "hourly": REGIONAL_HOURLY_VARS,
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=45.0,
            )
            df_chunk = _parse_regional_payload(_normalize_batch_payload(payload))
            if not df_chunk.empty:
                archive_frames.append(df_chunk)
            cur = c_end + timedelta(days=1)

    archive_df = pd.concat(archive_frames, ignore_index=True) if archive_frames else None
    if archive_df is not None:
        archive_df = archive_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    forecast_df: pd.DataFrame | None = None
    if include_forecast or end_d > archive_cap:
        payload_fc = get_json(
            sess,
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat_str,
                "longitude": lon_str,
                "hourly": REGIONAL_HOURLY_VARS,
                "wind_speed_unit": "ms",
                "timezone": "UTC",
                "past_days": 7,
                "forecast_days": 10,
            },
            timeout=45.0,
        )
        forecast_df = _parse_regional_payload(_normalize_batch_payload(payload_fc))

    combined = _combine_archive_and_forecast(archive_df, forecast_df)
    logger.info("Regional wind & temp: fetched %d hourly rows", len(combined))
    return combined
