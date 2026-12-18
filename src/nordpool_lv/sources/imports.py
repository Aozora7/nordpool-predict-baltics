"""JAO Nordic flow-based border capacity fetcher for EstLink (FI->EE) and NordBalt (SE4->LT)."""

import logging
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import requests

from nordpool_lv.config import JAO_FLOW_BASED_START_UTC
from nordpool_lv.http_client import build_session, get_json
from nordpool_lv.sources import ensure_utc_timestamp, to_utc_hourly_ns

logger = logging.getLogger(__name__)

JAO_MAX_BORDER_FLOW_URL = "https://publicationtool.jao.eu/nordic/api/data/maxBorderFlow"


def _fetch_window(
    session: requests.Session,
    win_start: pd.Timestamp,
    win_end: pd.Timestamp,
) -> pd.DataFrame | None:
    payload = get_json(
        session,
        JAO_MAX_BORDER_FLOW_URL,
        params={
            "FromUtc": win_start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "ToUtc": win_end.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        },
        timeout=30.0,
    )
    rows = payload.get("data") or []
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "dateTimeUtc" not in df.columns:
        return None

    out = pd.DataFrame(
        {
            "timestamp": to_utc_hourly_ns(pd.to_datetime(df["dateTimeUtc"], utc=True)),
            "border_FI_EE": pd.to_numeric(df.get("border_FI_EE", np.nan), errors="coerce"),
            "border_SE4_LT": pd.to_numeric(df.get("border_SE4_LT", np.nan), errors="coerce"),
        }
    )
    return out.groupby("timestamp", as_index=False)[["border_FI_EE", "border_SE4_LT"]].mean()


def fetch_jao_import_capacity(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch hourly FI->EE and SE4->LT max border flow capacity (MW) from JAO."""
    sess = session or build_session()
    cols = ["timestamp", "border_FI_EE", "border_SE4_LT", "baltic_import_capacity_mw"]

    jao_floor = pd.Timestamp(JAO_FLOW_BASED_START_UTC)
    start_ts = ensure_utc_timestamp(start_utc)
    end_ts = ensure_utc_timestamp(end_utc)

    effective_start = max(start_ts, jao_floor)
    if effective_start > end_ts:
        return pd.DataFrame(columns=cols)

    frames: list[pd.DataFrame] = []
    cur = effective_start
    window_idx = 0
    while cur <= end_ts:
        win_end = min(cur + timedelta(days=7), end_ts + timedelta(hours=1))
        if window_idx > 0:
            time.sleep(0.25)
        window_idx += 1

        try:
            df_w = _fetch_window(sess, cur, win_end)
            if df_w is not None and not df_w.empty:
                frames.append(df_w)
        except Exception as exc:
            logger.warning(
                "JAO 7d window %s..%s failed (%s); retrying 48h sub-windows", cur, win_end, exc
            )
            sub_cur = cur
            while sub_cur < win_end:
                sub_end = min(sub_cur + timedelta(hours=48), win_end)
                try:
                    time.sleep(0.3)
                    df_sub = _fetch_window(sess, sub_cur, sub_end)
                    if df_sub is not None and not df_sub.empty:
                        frames.append(df_sub)
                except Exception as sub_exc:
                    logger.warning(
                        "JAO 48h sub-window %s..%s failed: %s", sub_cur, sub_end, sub_exc
                    )
                sub_cur = sub_end

        cur = win_end

    if not frames:
        logger.warning("JAO returned no import capacity data for %s..%s", effective_start, end_ts)
        return pd.DataFrame(columns=cols)

    df = pd.concat(frames, ignore_index=True)
    df = df.groupby("timestamp", as_index=False)[["border_FI_EE", "border_SE4_LT"]].mean()
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["baltic_import_capacity_mw"] = df[["border_FI_EE", "border_SE4_LT"]].sum(axis=1, min_count=1)
    # Replace transient zero total-capacity glitches with last known non-zero value
    zero_mask = df["baltic_import_capacity_mw"] == 0
    if zero_mask.any():
        df.loc[zero_mask, "baltic_import_capacity_mw"] = np.nan
        df["baltic_import_capacity_mw"] = df["baltic_import_capacity_mw"].ffill()

    logger.info("JAO import capacity: fetched %d hourly rows", len(df))
    return df[cols]
