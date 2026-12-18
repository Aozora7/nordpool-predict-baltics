"""Spot electricity price fetchers (Elering NPS primary, Energy-Charts fallback)."""

import logging
import time
from datetime import timedelta

import pandas as pd
import requests

from nordpool_predict_baltics.config import ZONES
from nordpool_predict_baltics.http_client import build_session, get_json
from nordpool_predict_baltics.sources import ensure_utc_timestamp, to_utc_hourly_ns

logger = logging.getLogger(__name__)

ELERING_PRICE_URL = "https://dashboard.elering.ee/api/nps/price"
ENERGY_CHARTS_PRICE_URL = "https://api.energy-charts.info/price"


def _iter_chunks(start_utc: pd.Timestamp, end_utc: pd.Timestamp, chunk_days: int):
    cur = start_utc
    delta = timedelta(days=chunk_days)
    while cur <= end_utc:
        chunk_end = min(cur + delta - timedelta(seconds=1), end_utc)
        yield cur, chunk_end
        cur = chunk_end + timedelta(seconds=1)


def fetch_elering_prices(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    *,
    session: requests.Session | None = None,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    """Fetch Nord Pool day-ahead spot prices from Elering NPS API (c/kWh ex-VAT)."""
    sess = session or build_session()
    start_ts = ensure_utc_timestamp(start_utc)
    end_ts = ensure_utc_timestamp(end_utc)

    zone_frames: dict[str, list[pd.DataFrame]] = {z: [] for z in zones}

    for chunk_idx, (c_start, c_end) in enumerate(_iter_chunks(start_ts, end_ts, chunk_days=180)):
        if chunk_idx > 0:
            time.sleep(0.2)
        payload = get_json(
            sess,
            ELERING_PRICE_URL,
            params={
                "start": c_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": c_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        if (
            not payload
            or not payload.get("success", True)
            or not isinstance(payload.get("data"), dict)
        ):
            raise ValueError(f"Unexpected Elering price response: {payload}")

        data = payload["data"]
        for zone in zones:
            records = data.get(zone, [])
            if not records:
                continue
            df_z = pd.DataFrame(records)
            if df_z.empty or "timestamp" not in df_z.columns or "price" not in df_z.columns:
                continue
            df_z["timestamp"] = to_utc_hourly_ns(
                pd.to_datetime(df_z["timestamp"], unit="s", utc=True)
            )
            df_z[f"price_{zone}"] = pd.to_numeric(df_z["price"], errors="coerce") / 10.0
            zone_frames[zone].append(df_z[["timestamp", f"price_{zone}"]])

    merged: pd.DataFrame | None = None
    for zone in zones:
        col = f"price_{zone}"
        if zone_frames[zone]:
            df_zone = pd.concat(zone_frames[zone], ignore_index=True)
            df_zone = df_zone.groupby("timestamp", as_index=False)[col].mean()
        else:
            df_zone = pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                    col: pd.Series(dtype="float64"),
                }
            )
        merged = (
            df_zone if merged is None else pd.merge(merged, df_zone, on="timestamp", how="outer")
        )

    if merged is None or merged.empty:
        cols = ["timestamp"] + [f"price_{z}" for z in zones]
        return pd.DataFrame(columns=cols)

    return merged.sort_values("timestamp").reset_index(drop=True)


def fetch_energy_charts_prices(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    *,
    session: requests.Session | None = None,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    """Fallback fetcher using Energy-Charts price API (c/kWh ex-VAT)."""
    sess = session or build_session()
    start_ts = ensure_utc_timestamp(start_utc)
    end_ts = ensure_utc_timestamp(end_utc)

    zone_frames: dict[str, list[pd.DataFrame]] = {z: [] for z in zones}

    for chunk_idx, (c_start, c_end) in enumerate(_iter_chunks(start_ts, end_ts, chunk_days=180)):
        if chunk_idx > 0:
            time.sleep(0.25)
        for zone in zones:
            payload = get_json(
                sess,
                ENERGY_CHARTS_PRICE_URL,
                params={
                    "bzn": zone.upper(),
                    "start": c_start.strftime("%Y-%m-%d"),
                    "end": c_end.strftime("%Y-%m-%d"),
                },
            )
            unix_seconds = payload.get("unix_seconds") or []
            prices = payload.get("price") or []
            if not unix_seconds or not prices:
                continue
            df_z = pd.DataFrame(
                {
                    "timestamp": to_utc_hourly_ns(pd.to_datetime(unix_seconds, unit="s", utc=True)),
                    f"price_{zone}": pd.to_numeric(prices, errors="coerce") / 10.0,
                }
            )
            zone_frames[zone].append(df_z)

    merged: pd.DataFrame | None = None
    for zone in zones:
        col = f"price_{zone}"
        if zone_frames[zone]:
            df_zone = pd.concat(zone_frames[zone], ignore_index=True)
            df_zone = df_zone.groupby("timestamp", as_index=False)[col].mean()
        else:
            df_zone = pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                    col: pd.Series(dtype="float64"),
                }
            )
        merged = (
            df_zone if merged is None else pd.merge(merged, df_zone, on="timestamp", how="outer")
        )

    if merged is None or merged.empty:
        cols = ["timestamp"] + [f"price_{z}" for z in zones]
        return pd.DataFrame(columns=cols)

    return merged.sort_values("timestamp").reset_index(drop=True)


def fetch_spot_prices(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    *,
    session: requests.Session | None = None,
    zones: tuple[str, ...] = ZONES,
) -> pd.DataFrame:
    """Fetch hourly spot prices (c/kWh ex-VAT) via Elering with Energy-Charts fallback."""
    sess = session or build_session()
    try:
        df = fetch_elering_prices(start_utc, end_utc, session=sess, zones=zones)
        if not df.empty:
            logger.info("Elering prices: fetched %d hourly rows", len(df))
            return df
        logger.warning("Elering returned empty price dataset; falling back to Energy-Charts")
    except Exception as exc:
        logger.warning("Elering price fetch failed (%s); falling back to Energy-Charts", exc)

    df = fetch_energy_charts_prices(start_utc, end_utc, session=sess, zones=zones)
    logger.info("Energy-Charts fallback prices: fetched %d hourly rows", len(df))
    return df
