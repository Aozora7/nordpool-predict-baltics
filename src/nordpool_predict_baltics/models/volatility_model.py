"""Stage 2: Daily price volatility likelihood XGBoost classifier."""

import logging
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from nordpool_predict_baltics.config import ZONE_TIMEZONES

logger = logging.getLogger(__name__)

VOLATILE_THRESHOLD_PERCENTILE = 80
EPSILON = 1e-6


def _build_daily_features(df: pd.DataFrame, zone: str) -> pd.DataFrame:
    tz = ZoneInfo(ZONE_TIMEZONES[zone])
    work = df.copy()
    ts_local = pd.to_datetime(work["timestamp"], utc=True).dt.tz_convert(tz)
    work["_local_date"] = ts_local.dt.date

    agg_spec: dict[str, list[str] | str] = {}
    for col in [
        "baltic_wind_mw",
        "hydro_lv_mw",
        "fi_nuclear_mw",
        "baltic_import_capacity_mw",
        "solar_mean",
        "temp_mean",
    ]:
        if col in work.columns:
            agg_spec[col] = ["mean", "var"]

    holiday_col = f"holiday_{zone}"
    if holiday_col in work.columns:
        agg_spec[holiday_col] = "max"

    daily = work.groupby("_local_date").agg(agg_spec).reset_index()
    flat_cols: list[str] = []
    for col in daily.columns:
        if isinstance(col, tuple):
            if col[0] == "_local_date" or not col[1]:
                flat_cols.append("_local_date" if col[0] == "_local_date" else str(col[0]))
            else:
                flat_cols.append(f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(str(col))
    daily.columns = flat_cols

    wind_var = daily.get("baltic_wind_mw_var", pd.Series(0.0, index=daily.index)).fillna(0.0)
    stable_sum = (
        daily.get("hydro_lv_mw_mean", pd.Series(0.0, index=daily.index)).fillna(0.0)
        + daily.get("fi_nuclear_mw_mean", pd.Series(0.0, index=daily.index)).fillna(0.0)
        + daily.get("baltic_import_capacity_mw_mean", pd.Series(0.0, index=daily.index)).fillna(0.0)
        + daily.get("solar_mean_mean", pd.Series(0.0, index=daily.index)).fillna(0.0)
        + EPSILON
    )
    daily["wind_impact_factor"] = (wind_var / stable_sum).replace([np.inf, -np.inf], np.nan)
    return daily


def predict_daily_volatility(df: pd.DataFrame, zone: str) -> pd.Series:
    """Train daily volatility classifier for zone and return hourly volatility probabilities."""
    tz = ZoneInfo(ZONE_TIMEZONES[zone])
    price_col = f"price_{zone}"
    work = df.copy()
    ts_local = pd.to_datetime(work["timestamp"], utc=True).dt.tz_convert(tz)
    work["_local_date"] = ts_local.dt.date

    daily_features = _build_daily_features(work, zone)
    daily_stats = (
        work.groupby("_local_date")[price_col]
        .agg(price_variance="var", price_count="count")
        .reset_index()
    )
    daily_stats.loc[daily_stats["price_count"] < 12, "price_variance"] = np.nan
    merged = pd.merge(
        daily_features,
        daily_stats[["_local_date", "price_variance"]],
        on="_local_date",
        how="left",
    )

    train_daily = merged.dropna(subset=["price_variance"]).copy()
    feature_cols = [c for c in daily_features.columns if c != "_local_date"]

    if len(train_daily) < 20 or not feature_cols:
        logger.warning("Insufficient daily history for %s volatility model; returning 0.0", zone)
        return pd.Series(0.0, index=df.index, dtype="float64")

    threshold = float(train_daily["price_variance"].quantile(VOLATILE_THRESHOLD_PERCENTILE / 100.0))
    y_train = (train_daily["price_variance"] >= threshold).astype(int)

    if y_train.nunique() < 2:
        const_prob = float(y_train.mean())
        return pd.Series(const_prob, index=df.index, dtype="float64")

    medians = train_daily[feature_cols].median(numeric_only=True).fillna(0.0)
    X_train = train_daily[feature_cols].fillna(medians)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train_scaled, y_train, verbose=False)

    X_all = daily_features[feature_cols].fillna(medians)
    X_all_scaled = scaler.transform(X_all)
    probs = clf.predict_proba(X_all_scaled)[:, 1]
    date_to_prob = dict(zip(daily_features["_local_date"], probs))
    return work["_local_date"].map(date_to_prob).astype("float64")
