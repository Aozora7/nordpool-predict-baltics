"""Energy-Charts public power generation fetcher for Baltic wind, LV hydro, and FI nuclear."""

import logging
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from nordpool_predict_baltics.http_client import build_session, get_json
from nordpool_predict_baltics.sources import to_utc_hourly_ns

logger = logging.getLogger(__name__)

ENERGY_CHARTS_POWER_URL = "https://api.energy-charts.info/public_power"


def _extract_series(payload: dict, type_name: str) -> pd.Series | None:
    unix_seconds = payload.get("unix_seconds") or []
    if not unix_seconds:
        return None
    for prod in payload.get("production_types") or []:
        if prod.get("name") == type_name:
            vals = prod.get("data") or []
            if len(vals) != len(unix_seconds):
                continue
            return pd.Series(pd.to_numeric(vals, errors="coerce"), dtype="float64")
    return None


def fetch_generation(
    start_date: str | date,
    end_date: str | date,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch hourly Baltic onshore wind, Latvia run-of-river hydro, and Finland nuclear MW."""
    sess = session or build_session()
    start_d = pd.Timestamp(start_date).date()
    today_utc = pd.Timestamp.now("UTC").date()
    end_d = min(pd.Timestamp(end_date).date(), today_utc)

    expected_cols = [
        "timestamp",
        "wind_lv_mw",
        "wind_ee_mw",
        "wind_lt_mw",
        "baltic_wind_mw",
        "hydro_lv_mw",
        "fi_nuclear_mw",
    ]
    if start_d > end_d:
        return pd.DataFrame(columns=expected_cols)

    country_targets = {
        "lv": [("Wind onshore", "wind_lv_mw"), ("Hydro Run-of-River", "hydro_lv_mw")],
        "ee": [("Wind onshore", "wind_ee_mw")],
        "lt": [("Wind onshore", "wind_lt_mw")],
        "fi": [("Nuclear", "fi_nuclear_mw")],
    }

    country_frames: dict[str, list[pd.DataFrame]] = {c: [] for c in country_targets}

    def _fetch_chunk(country: str, c_start: date, c_end: date, targets: list[tuple[str, str]]):
        payload = get_json(
            sess,
            ENERGY_CHARTS_POWER_URL,
            params={
                "country": country,
                "start": c_start.strftime("%Y-%m-%d"),
                "end": c_end.strftime("%Y-%m-%d"),
            },
            timeout=45.0,
        )
        unix_seconds = payload.get("unix_seconds") or []
        if not unix_seconds:
            return None
        chunk_dict: dict[str, object] = {
            "timestamp": to_utc_hourly_ns(pd.to_datetime(unix_seconds, unit="s", utc=True))
        }
        for api_name, col_name in targets:
            series = _extract_series(payload, api_name)
            chunk_dict[col_name] = series.to_numpy() if series is not None else np.nan
        df_c = pd.DataFrame(chunk_dict)
        value_cols = [col_name for _, col_name in targets]
        return df_c.groupby("timestamp", as_index=False)[value_cols].mean()

    cur = start_d
    req_idx = 0
    while cur <= end_d:
        c_end = min(cur + timedelta(days=364), end_d)
        for country, targets in country_targets.items():
            if req_idx > 0:
                time.sleep(0.5)
            req_idx += 1
            try:
                df_c = _fetch_chunk(country, cur, c_end, targets)
                if df_c is not None and not df_c.empty:
                    country_frames[country].append(df_c)
            except Exception as exc:
                if (c_end - cur).days < 90:
                    logger.warning(
                        "Energy-Charts chunk failed for %s (%s..%s): %s",
                        country,
                        cur,
                        c_end,
                        exc,
                    )
                    continue
                logger.warning(
                    "Energy-Charts 365d chunk failed for %s (%s..%s): %s; retrying 90d sub-chunks",
                    country,
                    cur,
                    c_end,
                    exc,
                )
                sub_cur = cur
                while sub_cur <= c_end:
                    sub_end = min(sub_cur + timedelta(days=89), c_end)
                    time.sleep(0.5)
                    try:
                        df_sub = _fetch_chunk(country, sub_cur, sub_end, targets)
                        if df_sub is not None and not df_sub.empty:
                            country_frames[country].append(df_sub)
                    except Exception as sub_exc:
                        logger.warning(
                            "Energy-Charts 90d sub-chunk failed for %s (%s..%s): %s",
                            country,
                            sub_cur,
                            sub_end,
                            sub_exc,
                        )
                    sub_cur = sub_end + timedelta(days=1)

        cur = c_end + timedelta(days=1)

    merged: pd.DataFrame | None = None
    for country, targets in country_targets.items():
        value_cols = [col_name for _, col_name in targets]
        if country_frames[country]:
            df_all = pd.concat(country_frames[country], ignore_index=True)
            df_all = df_all.groupby("timestamp", as_index=False)[value_cols].mean()
        else:
            df_all = pd.DataFrame(
                {"timestamp": pd.Series(dtype="datetime64[ns, UTC]")}
                | {c: pd.Series(dtype="float64") for c in value_cols}
            )
        merged = df_all if merged is None else pd.merge(merged, df_all, on="timestamp", how="outer")

    if merged is None or merged.empty:
        return pd.DataFrame(columns=expected_cols)

    wind_cols = ["wind_lv_mw", "wind_ee_mw", "wind_lt_mw"]
    for col in wind_cols + ["hydro_lv_mw", "fi_nuclear_mw"]:
        if col not in merged.columns:
            merged[col] = np.nan

    non_null_wind = merged[wind_cols].notna().sum(axis=1)
    wind_sum = merged[wind_cols].sum(axis=1, min_count=1)
    merged["baltic_wind_mw"] = np.where(non_null_wind >= 2, wind_sum, np.nan)

    # Clip negative sensor noise on generation
    for col in [
        "wind_lv_mw",
        "wind_ee_mw",
        "wind_lt_mw",
        "baltic_wind_mw",
        "hydro_lv_mw",
        "fi_nuclear_mw",
    ]:
        merged[col] = merged[col].clip(lower=0.0)

    merged = merged[expected_cols].sort_values("timestamp").reset_index(drop=True)
    logger.info("Energy-Charts generation: fetched %d hourly rows", len(merged))
    return merged
