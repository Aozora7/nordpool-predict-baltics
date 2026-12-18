"""Stage 3a: Zone hourly spot price XGBoost regressor."""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from nordpool_predict_baltics.features import price_feature_cols

logger = logging.getLogger(__name__)


def train_and_predict_zone_prices(
    df_full: pd.DataFrame,
    df_window: pd.DataFrame,
    zone: str,
) -> tuple[pd.Series, dict[str, float]]:
    """Train zone price XGBRegressor, evaluate holdout + random splits, and predict df_window."""
    price_col = f"price_{zone}"
    feature_cols = price_feature_cols(df_full, zone)
    core_required = [
        c
        for c in [price_col, "baltic_wind_mw", "hydro_lv_mw", "solar_mean", "temp_mean"]
        if c in df_full.columns
    ]

    train_df = df_full.dropna(subset=core_required).copy()
    if len(train_df) < 120:
        raise ValueError(f"Insufficient training rows for {zone} price model: {len(train_df)}")

    lower_limit = float(train_df[price_col].quantile(0.0008))
    upper_limit = float(train_df[price_col].quantile(0.9995))
    y_all = np.clip(train_df[price_col].astype(float), lower_limit, upper_limit)
    X_all = train_df[feature_cols]

    base_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "n_estimators": 4000,
        "max_depth": 6,
        "learning_rate": 0.015,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "gamma": 0.02,
        "reg_alpha": 1.5,
        "reg_lambda": 0.1,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }

    # 1. Chronological 30-day (720h) holdout evaluation (or 20% for smaller datasets)
    holdout_size = 720 if len(train_df) >= 3600 else max(24, int(len(train_df) * 0.2))
    X_chron_train, X_chron_test = X_all.iloc[:-holdout_size], X_all.iloc[-holdout_size:]
    y_chron_train, y_chron_test = y_all.iloc[:-holdout_size], y_all.iloc[-holdout_size:]

    chron_model = XGBRegressor(**base_params, early_stopping_rounds=50)
    chron_model.fit(
        X_chron_train,
        y_chron_train,
        eval_set=[(X_chron_test, y_chron_test)],
        verbose=False,
    )
    chron_pred = chron_model.predict(X_chron_test)
    holdout_mae = float(mean_absolute_error(y_chron_test, chron_pred))
    holdout_rmse = float(np.sqrt(mean_squared_error(y_chron_test, chron_pred)))
    holdout_r2 = float(r2_score(y_chron_test, chron_pred))

    # 2. Random 10% split (aligned with vividfog/nordpool-predict-fi evaluation)
    X_rand_train, X_rand_test, y_rand_train, y_rand_test = train_test_split(
        X_all, y_all, test_size=0.10, random_state=42, shuffle=True
    )
    rand_model = XGBRegressor(**base_params, early_stopping_rounds=50)
    rand_model.fit(
        X_rand_train,
        y_rand_train,
        eval_set=[(X_rand_test, y_rand_test)],
        verbose=False,
    )
    rand_pred = rand_model.predict(X_rand_test)
    rand_mae = float(mean_absolute_error(y_rand_test, rand_pred))
    rand_r2 = float(r2_score(y_rand_test, rand_pred))
    best_iter = max(50, int(getattr(rand_model, "best_iteration", 500) or 500))

    # 3. Refit final model on 100% of historical rows with optimal tree count
    final_params = dict(base_params)
    final_params["n_estimators"] = best_iter
    final_model = XGBRegressor(**final_params)
    final_model.fit(X_all, y_all, verbose=False)

    preds = pd.Series(
        final_model.predict(df_window[feature_cols]),
        index=df_window.index,
        dtype="float64",
    )

    metrics = {
        "holdout_30d_mae_ckwh": round(holdout_mae, 4),
        "holdout_30d_rmse_ckwh": round(holdout_rmse, 4),
        "holdout_30d_r2": round(holdout_r2, 4),
        "random_10pct_mae_ckwh": round(rand_mae, 4),
        "random_10pct_r2": round(rand_r2, 4),
        "best_iteration": float(best_iter),
        "train_rows": float(len(train_df)),
    }
    logger.info(
        "[%s] Price model: 30d-holdout MAE=%.2f c/kWh (R²=%.3f) | random-10%% MAE=%.2f (R²=%.3f)",
        zone.upper(),
        holdout_mae,
        holdout_r2,
        rand_mae,
        rand_r2,
    )
    return preds, metrics
