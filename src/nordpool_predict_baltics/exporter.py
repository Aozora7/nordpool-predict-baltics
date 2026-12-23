"""Strict JSON exporters for structured Baltic forecasts and nordpool-predict-fi arrays."""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from nordpool_predict_baltics.config import ZONE_TIMEZONES
from nordpool_predict_baltics.sources.holidays_src import get_zone_holidays


def _clean_float(value: Any, *, digits: int | None = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _ts_to_ms(ts: pd.Timestamp) -> int:
    utc_ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return int((utc_ts - epoch) // pd.Timedelta("1ms"))


def _write_strict_json(path: Path, data: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent)
    path.write_text(text + "\n", encoding="utf-8")


def export_zone_predictions(
    df_zone_window: pd.DataFrame,
    zone: str,
    output_dir: str | Path,
    *,
    generated_at: str,
    model_metrics: dict[str, Any],
    now_utc: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Export forecast.json, prediction.json, prediction_scaled.json, and averages.json."""
    tz_name = ZONE_TIMEZONES[zone]
    tz = ZoneInfo(tz_name)
    now_ts = now_utc if now_utc is not None else pd.Timestamp.now("UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    future_cutoff = now_ts.ceil("h")

    work = df_zone_window.sort_values("timestamp").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(work["timestamp"], utc=True)
    ts_local = ts_utc.dt.tz_convert(tz)
    work["_ts_ms"] = [_ts_to_ms(t) for t in ts_utc]
    work["_local_date"] = ts_local.dt.date
    price_col = f"price_{zone}"

    hourly_records: list[dict[str, Any]] = []
    prediction_array: list[list[Any]] = []
    prediction_scaled_array: list[list[Any]] = []

    for idx, row in work.iterrows():
        ts_val = ts_utc.iloc[idx]
        ts_ms = int(row["_ts_ms"])
        pred_ckwh = _clean_float(row.get("predicted_ckwh"))
        unscaled_ckwh = _clean_float(row.get("predicted_unscaled_ckwh"))
        scaled_ckwh = _clean_float(row.get("predicted_scaled_ckwh"))
        actual_ckwh = _clean_float(row.get(price_col))
        vol_prob = _clean_float(row.get("volatile_likelihood"))
        wind_mw = _clean_float(row.get("baltic_wind_mw"), digits=2)
        hydro_mw = _clean_float(row.get("hydro_lv_mw"), digits=2)
        spike_risk = bool(row.get("spike_risk", False))

        hourly_records.append(
            {
                "timestamp": ts_val.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "timestamp_ms": ts_ms,
                "predicted_ckwh": pred_ckwh,
                "predicted_unscaled_ckwh": unscaled_ckwh,
                "actual_ckwh": actual_ckwh,
                "spike_risk": spike_risk,
                "volatile_likelihood": vol_prob,
                "baltic_wind_mw": wind_mw,
                "hydro_lv_mw": hydro_mw,
            }
        )
        prediction_array.append([ts_ms, pred_ckwh])
        if ts_val >= future_cutoff:
            prediction_scaled_array.append([ts_ms, scaled_ckwh])

    daily_records: list[dict[str, Any]] = []
    averages_array: list[list[Any]] = []
    for local_date, grp in work.groupby("_local_date", sort=True):
        day_start_local = datetime(local_date.year, local_date.month, local_date.day, tzinfo=tz)
        day_start_ms = _ts_to_ms(pd.Timestamp(day_start_local).tz_convert("UTC"))
        preds = grp["predicted_ckwh"].dropna()
        avg_val = _clean_float(preds.mean()) if not preds.empty else None
        min_val = _clean_float(preds.min()) if not preds.empty else None
        max_val = _clean_float(preds.max()) if not preds.empty else None

        daily_records.append(
            {
                "date": local_date.isoformat(),
                "timestamp_ms": day_start_ms,
                "avg_predicted_ckwh": avg_val,
                "min_predicted_ckwh": min_val,
                "max_predicted_ckwh": max_val,
            }
        )
        averages_array.append([day_start_ms, avg_val])

    forecast_doc = {
        "zone": zone.upper(),
        "timezone": tz_name,
        "unit": "c/kWh",
        "vat_included": False,
        "resolution": "1h",
        "generated_at": generated_at,
        "holidays": get_zone_holidays(zone, work["_local_date"]),
        "model_metrics": model_metrics,
        "daily_averages": daily_records,
        "hourly": hourly_records,
    }

    zone_dir = Path(output_dir) / zone
    _write_strict_json(zone_dir / "forecast.json", forecast_doc, indent=2)
    _write_strict_json(zone_dir / "prediction.json", prediction_array, indent=None)
    _write_strict_json(zone_dir / "prediction_scaled.json", prediction_scaled_array, indent=None)
    _write_strict_json(zone_dir / "averages.json", averages_array, indent=None)

    return forecast_doc


def export_index(
    output_dir: str | Path,
    *,
    generated_at: str,
    zones: list[str],
    zone_metrics: dict[str, Any],
    shared_metrics: dict[str, Any],
    include_history: bool = False,
) -> dict[str, Any]:
    """Write top-level output/index.json summarizing zones, files, and metrics."""
    files_map: dict[str, dict[str, str]] = {}
    for z in zones:
        entry = {
            "forecast": f"{z}/forecast.json",
            "prediction": f"{z}/prediction.json",
            "prediction_scaled": f"{z}/prediction_scaled.json",
            "averages": f"{z}/averages.json",
        }
        if include_history:
            entry["history"] = f"{z}/history.json"
        files_map[z] = entry
    index_doc = {
        "generated_at": generated_at,
        "unit": "c/kWh",
        "vat_included": False,
        "resolution": "1h",
        "zones": [z.upper() for z in zones],
        "files": files_map,
        "model_metrics": {
            "shared": shared_metrics,
            "zones": zone_metrics,
        },
    }
    _write_strict_json(Path(output_dir) / "index.json", index_doc, indent=2)
    return index_doc
