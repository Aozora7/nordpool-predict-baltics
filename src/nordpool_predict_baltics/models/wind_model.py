"""Stage 1a: Baltic total wind power generation XGBoost sub-model."""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from nordpool_predict_baltics.features import wind_feature_cols

logger = logging.getLogger(__name__)


def predict_missing_baltic_wind(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train wind power regressor on observed hours and fill missing/future baltic_wind_mw."""
    out = df.copy()
    feat_cols = wind_feature_cols(out)
    target_col = "baltic_wind_mw"

    if target_col not in out.columns or not feat_cols:
        raise ValueError("Missing baltic_wind_mw or wind weather features")

    train_df = out.dropna(subset=[target_col] + feat_cols).copy()
    if len(train_df) < 48:
        raise ValueError(f"Insufficient training rows for wind model: {len(train_df)}")

    X = train_df[feat_cols]
    y = train_df[target_col].astype(float)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, shuffle=False)

    es_params = {
        "n_estimators": 2000,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "early_stopping_rounds": 50,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }
    es_model = XGBRegressor(**es_params)
    es_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_pred = np.clip(es_model.predict(X_val), 0.0, None)
    mae_mw = float(mean_absolute_error(y_val, val_pred))
    r2 = float(r2_score(y_val, val_pred))
    best_iter = max(50, int(getattr(es_model, "best_iteration", 200) or 200))

    final_params = {k: v for k, v in es_params.items() if k != "early_stopping_rounds"}
    final_params["n_estimators"] = best_iter
    final_model = XGBRegressor(**final_params)
    final_model.fit(X, y, verbose=False)

    missing_mask = out[target_col].isna() & out[feat_cols].notna().all(axis=1)
    if missing_mask.any():
        preds = np.clip(final_model.predict(out.loc[missing_mask, feat_cols]), 0.0, None)
        out.loc[missing_mask, target_col] = preds

    metrics = {
        "mae_mw": round(mae_mw, 3),
        "r2": round(r2, 4),
        "best_iteration": float(best_iter),
        "train_rows": float(len(train_df)),
        "filled_rows": float(int(missing_mask.sum())),
    }
    logger.info(
        "Wind model: val MAE=%.1f MW, R²=%.3f, filled %d hours",
        mae_mw,
        r2,
        int(missing_mask.sum()),
    )
    return out, metrics
