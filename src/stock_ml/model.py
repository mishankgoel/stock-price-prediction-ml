"""Causal feature engineering, ML model training, evaluation, and multi-day forecasting."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import compute_technical_indicators

FEATURE_COLUMNS: tuple[str, ...] = (
    "close_lag_1",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "sma_5_ratio_lag_1",
    "sma_20_ratio_lag_1",
    "sma_50_ratio_lag_1",
    "ema_20_ratio_lag_1",
    "ma_spread_ratio_lag_1",
    "volatility_20_lag_1",
    "intraday_range_lag_1",
)


@dataclass(frozen=True)
class ModelMetrics:
    """Regression and directional accuracy metrics on the chronological holdout set."""

    model_name: str
    mae: float
    rmse: float
    mape_pct: float
    r2: float
    directional_accuracy_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StockPredictionResult:
    """Container holding holdout predictions, metrics, best model, and forward forecast."""

    ticker: str
    best_model_name: str
    metrics: list[ModelMetrics]
    test_frame: pd.DataFrame
    forecast_frame: pd.DataFrame


def build_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal features (t-1 and earlier) to predict Close_t without data leakage."""
    work = df if "sma_50" in df.columns else compute_technical_indicators(df)
    work = work.copy()

    work["close_lag_1"] = work["Close"].shift(1)
    work["sma_5_lag_1"] = work["sma_5"].shift(1)
    work["sma_20_lag_1"] = work["sma_20"].shift(1)
    work["sma_50_lag_1"] = work["sma_50"].shift(1)
    work["ema_20_lag_1"] = work["ema_20"].shift(1)

    work["return_lag_1"] = work["daily_return"].shift(1)
    work["return_lag_2"] = work["daily_return"].shift(2)
    work["return_lag_3"] = work["daily_return"].shift(3)
    work["return_lag_5"] = work["Close"].pct_change(5).shift(1)

    # Scale-invariant moving average ratios so tree models generalize across price levels
    work["sma_5_ratio_lag_1"] = (work["sma_5_lag_1"] / work["close_lag_1"]) - 1.0
    work["sma_20_ratio_lag_1"] = (work["sma_20_lag_1"] / work["close_lag_1"]) - 1.0
    work["sma_50_ratio_lag_1"] = (work["sma_50_lag_1"] / work["close_lag_1"]) - 1.0
    work["ema_20_ratio_lag_1"] = (work["ema_20_lag_1"] / work["close_lag_1"]) - 1.0
    work["ma_spread_ratio_lag_1"] = (work["sma_20_lag_1"] / work["sma_50_lag_1"]) - 1.0
    work["volatility_20_lag_1"] = work["volatility_20"].shift(1)
    work["intraday_range_lag_1"] = ((work["High"] - work["Low"]) / work["Close"]).shift(1)
    work["target_return"] = (work["Close"] / work["close_lag_1"]) - 1.0

    needed = ["Date", "Close", "sma_5_lag_1", "target_return", *FEATURE_COLUMNS]
    return work[needed].dropna().reset_index(drop=True)


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_close: np.ndarray,
) -> ModelMetrics:
    """Compute MAE, RMSE, MAPE, R2, and directional accuracy against prior day's close."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1.0, y_true))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    actual_dir = np.sign(y_true - prev_close)
    pred_dir = np.sign(y_pred - prev_close)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)

    return ModelMetrics(
        model_name=model_name,
        mae=round(mae, 3),
        rmse=round(rmse, 3),
        mape_pct=round(mape, 3),
        r2=round(r2, 4),
        directional_accuracy_pct=round(dir_acc, 2),
    )


def _create_models() -> dict[str, object]:
    """Instantiate candidate ML models (predicting next-day return)."""
    return {
        "RidgeRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=5.0)),
            ]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=150,
            max_depth=6,
            min_samples_leaf=5,
            random_state=42,
        ),
    }


def forecast_next_days(
    raw_df: pd.DataFrame,
    fitted_model: object,
    residual_std: float,
    horizon: int = 5,
) -> pd.DataFrame:
    """Recursively forecast the next `horizon` business days using causal rolling features."""
    history = raw_df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    history["Date"] = pd.to_datetime(history["Date"])

    median_range_ratio = float(((history["High"] - history["Low"]) / history["Close"]).tail(20).median())
    median_volume = int(history["Volume"].tail(20).median())

    future_dates = pd.bdate_range(start=history["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    rows: list[dict] = []

    for step_idx, next_date in enumerate(future_dates, start=1):
        prev_close = float(history["Close"].iloc[-1])
        placeholder = pd.DataFrame(
            [
                {
                    "Date": next_date,
                    "Open": prev_close,
                    "High": prev_close * (1 + median_range_ratio / 2),
                    "Low": prev_close * (1 - median_range_ratio / 2),
                    "Close": prev_close,
                    "Volume": median_volume,
                }
            ]
        )
        extended = pd.concat([history, placeholder], ignore_index=True)
        feat_df = build_ml_features(extended)
        latest_x = feat_df[list(FEATURE_COLUMNS)].iloc[[-1]]
        pred_return = float(fitted_model.predict(latest_x)[0])
        pred_close = prev_close * (1.0 + pred_return)

        margin = 1.96 * residual_std * np.sqrt(step_idx)
        rows.append(
            {
                "Date": next_date,
                "predicted_close": round(pred_close, 2),
                "lower_95": round(max(0.01, pred_close - margin), 2),
                "upper_95": round(pred_close + margin, 2),
            }
        )

        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [
                        {
                            "Date": next_date,
                            "Open": prev_close,
                            "High": pred_close * (1 + median_range_ratio / 2),
                            "Low": pred_close * (1 - median_range_ratio / 2),
                            "Close": pred_close,
                            "Volume": median_volume,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return pd.DataFrame(rows)


def train_and_evaluate(
    df: pd.DataFrame,
    ticker: str,
    test_ratio: float = 0.2,
    forecast_horizon: int = 5,
) -> StockPredictionResult:
    """Train ML models on a chronological split, compare against SMA-5 baseline, and forecast."""
    if not 0.1 <= test_ratio <= 0.4:
        raise ValueError("test_ratio must be between 0.1 and 0.4")

    feat_df = build_ml_features(df)
    split_idx = int(len(feat_df) * (1.0 - test_ratio))
    if split_idx < 30 or (len(feat_df) - split_idx) < 10:
        raise ValueError("Insufficient rows after feature windowing for train/test split")

    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    X_train = train_df[list(FEATURE_COLUMNS)]
    y_train_ret = train_df["target_return"].to_numpy()
    X_test = test_df[list(FEATURE_COLUMNS)]
    y_test_close = test_df["Close"].to_numpy()
    prev_close_test = test_df["close_lag_1"].to_numpy()

    # 1. Statistical Moving Average baseline (5-day SMA from t-1)
    ma_pred = test_df["sma_5_lag_1"].to_numpy()
    test_df["pred_MovingAvgBaseline"] = ma_pred
    metrics: list[ModelMetrics] = [
        evaluate_predictions("MovingAvgBaseline", y_test_close, ma_pred, prev_close_test)
    ]

    # 2. ML models predicting next-day return, reconstructed to price level
    models = _create_models()
    fitted_models: dict[str, object] = {}
    ml_metrics: list[ModelMetrics] = []

    for name, model in models.items():
        model.fit(X_train, y_train_ret)
        pred_ret = model.predict(X_test)
        pred_close = prev_close_test * (1.0 + pred_ret)
        test_df[f"pred_{name}"] = pred_close
        m = evaluate_predictions(name, y_test_close, pred_close, prev_close_test)
        metrics.append(m)
        ml_metrics.append(m)
        fitted_models[name] = model

    best_ml = min(ml_metrics, key=lambda m: m.rmse)
    best_model = fitted_models[best_ml.model_name]

    residuals = y_test_close - test_df[f"pred_{best_ml.model_name}"].to_numpy()
    residual_std = float(np.std(residuals, ddof=1))

    # Refit winning ML model on all available feature rows before projecting forward
    best_model.fit(feat_df[list(FEATURE_COLUMNS)], feat_df["target_return"].to_numpy())
    forecast_df = forecast_next_days(
        df,
        fitted_model=best_model,
        residual_std=residual_std,
        horizon=forecast_horizon,
    )

    return StockPredictionResult(
        ticker=ticker.upper(),
        best_model_name=best_ml.model_name,
        metrics=metrics,
        test_frame=test_df,
        forecast_frame=forecast_df,
    )
