"""Stage 3a: Zone hourly spot price XGBoost ensemble (PseudoHuber + SquaredError)."""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from nordpool_predict_baltics.features import (
    GENERATION_DERIVED_COLS,
    add_generation_derived_features,
    price_feature_cols,
)

logger = logging.getLogger(__name__)

HUBER_SLOPE = 3.0


def _ensure_window_generation_features(
    full_df: pd.DataFrame,
    df_window: pd.DataFrame,
) -> pd.DataFrame:
    """Populate post-Stage-1 causal rolling features on df_window from full_df."""
    missing = [
        c for c in GENERATION_DERIVED_COLS if c in full_df.columns and c not in df_window.columns
    ]
    if not missing:
        return df_window
    if "timestamp" in full_df.columns and "timestamp" in df_window.columns:
        out = df_window.copy()
        lookup = full_df.drop_duplicates(subset=["timestamp"]).set_index("timestamp")
        for col in missing:
            out[col] = out["timestamp"].map(lookup[col])
        return out
    return add_generation_derived_features(df_window)


def train_and_predict_zone_prices(
    df_full: pd.DataFrame,
    df_window: pd.DataFrame,
    zone: str,
) -> tuple[pd.Series, dict[str, float]]:
    """Train PseudoHuber + L2 XGBoost ensemble, evaluate splits, and predict df_window."""
    price_col = f"price_{zone}"
    full_df = add_generation_derived_features(df_full)
    window_df = _ensure_window_generation_features(full_df, df_window)

    feature_cols = price_feature_cols(full_df, zone)
    core_required = [
        c
        for c in [price_col, "baltic_wind_mw", "hydro_lv_mw", "solar_mean", "temp_mean"]
        if c in full_df.columns
    ]

    train_df = full_df.dropna(subset=core_required).copy()
    if len(train_df) < 120:
        raise ValueError(f"Insufficient training rows for {zone} price model: {len(train_df)}")

    lower_limit = float(train_df[price_col].quantile(0.0008))
    upper_limit = float(train_df[price_col].quantile(0.9995))
    y_all = np.clip(train_df[price_col].astype(float), lower_limit, upper_limit)
    X_all = train_df[feature_cols]

    base_params = {
        "max_depth": 6,
        "learning_rate": 0.025,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "gamma": 0.02,
        "reg_alpha": 1.5,
        "reg_lambda": 0.1,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }
    final_n_estimators = min(1800, max(300, len(train_df)))

    # 1. Chronological 30-day (720h) holdout evaluation (or 20% for smaller datasets)
    holdout_size = 720 if len(train_df) >= 3600 else max(24, int(len(train_df) * 0.2))
    X_chron_train, X_chron_test = X_all.iloc[:-holdout_size], X_all.iloc[-holdout_size:]
    y_chron_train, y_chron_test = y_all.iloc[:-holdout_size], y_all.iloc[-holdout_size:]

    chron_huber = XGBRegressor(
        **base_params,
        objective="reg:pseudohubererror",
        huber_slope=HUBER_SLOPE,
        eval_metric="rmse",
        n_estimators=2000,
        early_stopping_rounds=50,
    )
    chron_huber.fit(
        X_chron_train,
        y_chron_train,
        eval_set=[(X_chron_test, y_chron_test)],
        verbose=False,
    )

    chron_l2 = XGBRegressor(
        **base_params,
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=2000,
        early_stopping_rounds=50,
    )
    chron_l2.fit(
        X_chron_train,
        y_chron_train,
        eval_set=[(X_chron_test, y_chron_test)],
        verbose=False,
    )

    chron_pred = 0.5 * chron_huber.predict(X_chron_test) + 0.5 * chron_l2.predict(X_chron_test)
    holdout_mae = float(mean_absolute_error(y_chron_test, chron_pred))
    holdout_rmse = float(np.sqrt(mean_squared_error(y_chron_test, chron_pred)))
    holdout_r2 = float(r2_score(y_chron_test, chron_pred))

    # 2. Random 10% split (aligned with vividfog/nordpool-predict-fi evaluation)
    X_rand_train, X_rand_test, y_rand_train, y_rand_test = train_test_split(
        X_all, y_all, test_size=0.10, random_state=42, shuffle=True
    )
    rand_model = XGBRegressor(
        **base_params,
        objective="reg:pseudohubererror",
        huber_slope=HUBER_SLOPE,
        eval_metric="rmse",
        n_estimators=1000,
        early_stopping_rounds=50,
    )
    rand_model.fit(
        X_rand_train,
        y_rand_train,
        eval_set=[(X_rand_test, y_rand_test)],
        verbose=False,
    )
    rand_pred = rand_model.predict(X_rand_test)
    rand_mae = float(mean_absolute_error(y_rand_test, rand_pred))
    rand_r2 = float(r2_score(y_rand_test, rand_pred))

    # 3. Refit final 50/50 PseudoHuber + SquaredError ensemble on 100% of historical rows
    final_huber = XGBRegressor(
        **base_params,
        objective="reg:pseudohubererror",
        huber_slope=HUBER_SLOPE,
        n_estimators=final_n_estimators,
    )
    final_huber.fit(X_all, y_all, verbose=False)

    final_l2 = XGBRegressor(
        **base_params,
        objective="reg:squarederror",
        n_estimators=final_n_estimators,
    )
    final_l2.fit(X_all, y_all, verbose=False)

    ens_pred = 0.5 * final_huber.predict(window_df[feature_cols]) + 0.5 * final_l2.predict(
        window_df[feature_cols]
    )
    preds = pd.Series(ens_pred, index=window_df.index, dtype="float64")

    metrics = {
        "holdout_30d_mae_ckwh": round(holdout_mae, 4),
        "holdout_30d_rmse_ckwh": round(holdout_rmse, 4),
        "holdout_30d_r2": round(holdout_r2, 4),
        "random_10pct_mae_ckwh": round(rand_mae, 4),
        "random_10pct_r2": round(rand_r2, 4),
        "best_iteration": float(final_n_estimators),
        "train_rows": float(len(train_df)),
    }
    logger.info(
        "[%s] Price ensemble: 30d-holdout MAE=%.2f c/kWh (R²=%.3f) | "
        "random-10%% MAE=%.2f (R²=%.3f)",
        zone.upper(),
        holdout_mae,
        holdout_r2,
        rand_mae,
        rand_r2,
    )
    return preds, metrics
