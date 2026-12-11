"""Statistical trend analysis, moving averages, and market anomaly detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrendSummary:
    """Key statistical and technical metrics for a single ticker."""

    ticker: str
    start_date: str
    end_date: str
    trading_days: int
    start_close: float
    latest_close: float
    total_return_pct: float
    annualized_volatility_pct: float
    latest_sma_20: float
    latest_sma_50: float
    latest_sma_200: float
    current_regime: str
    golden_cross_count: int
    death_cross_count: int
    anomaly_count: int
    surge_count: int
    drop_count: int
    largest_surge_pct: float
    largest_drop_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich OHLCV data with moving averages, Bollinger Bands, volatility, and trend signals."""
    enriched = df.copy().sort_values("Date").reset_index(drop=True)

    enriched["daily_return"] = enriched["Close"].pct_change()
    enriched["sma_5"] = enriched["Close"].rolling(window=5, min_periods=5).mean()
    enriched["sma_20"] = enriched["Close"].rolling(window=20, min_periods=20).mean()
    enriched["sma_50"] = enriched["Close"].rolling(window=50, min_periods=50).mean()
    enriched["sma_200"] = enriched["Close"].rolling(window=200, min_periods=50).mean()
    enriched["ema_20"] = enriched["Close"].ewm(span=20, adjust=False).mean()

    rolling_std_20 = enriched["Close"].rolling(window=20, min_periods=20).std()
    enriched["bb_upper"] = enriched["sma_20"] + 2.0 * rolling_std_20
    enriched["bb_lower"] = enriched["sma_20"] - 2.0 * rolling_std_20

    enriched["volatility_20"] = (
        enriched["daily_return"].rolling(window=20, min_periods=20).std() * np.sqrt(252.0)
    )
    enriched["volume_sma_20"] = enriched["Volume"].rolling(window=20, min_periods=1).mean()
    enriched["volume_ratio"] = enriched["Volume"] / enriched["volume_sma_20"].replace(0, np.nan)

    # Trend regime & Golden/Death Cross signals
    valid_ma = enriched["sma_20"].notna() & enriched["sma_50"].notna()
    enriched["bullish_regime"] = np.where(valid_ma, enriched["sma_20"] > enriched["sma_50"], np.nan)
    prev_regime = enriched["bullish_regime"].shift(1)
    enriched["crossover_signal"] = 0
    enriched.loc[(enriched["bullish_regime"] == 1.0) & (prev_regime == 0.0), "crossover_signal"] = 1
    enriched.loc[(enriched["bullish_regime"] == 0.0) & (prev_regime == 1.0), "crossover_signal"] = -1

    return enriched


def detect_anomalies(
    df: pd.DataFrame,
    z_threshold: float = 2.5,
    window: int = 20,
) -> pd.DataFrame:
    """Detect statistical return anomalies using a causal rolling Z-score baseline."""
    if "daily_return" not in df.columns:
        df = compute_technical_indicators(df)

    work = df.copy()
    # Shift rolling stats by 1 day so the anomaly itself doesn't inflate its own baseline std
    prior_mean = work["daily_return"].rolling(window=window, min_periods=window).mean().shift(1)
    prior_std = work["daily_return"].rolling(window=window, min_periods=window).std().shift(1)

    work["return_zscore"] = (work["daily_return"] - prior_mean) / prior_std.replace(0, np.nan)

    is_z_anomaly = work["return_zscore"].abs() >= z_threshold
    anomalies = work.loc[is_z_anomaly].copy()

    anomalies["anomaly_type"] = np.where(anomalies["daily_return"] >= 0, "SURGE", "DROP")
    anomalies["reason"] = np.where(
        anomalies["volume_ratio"] >= 1.5,
        "Statistically significant price shock with elevated volume",
        "Statistically significant daily return outlier",
    )

    cols = [
        "Date",
        "Close",
        "daily_return",
        "return_zscore",
        "volume_ratio",
        "anomaly_type",
        "reason",
    ]
    return anomalies[cols].reset_index(drop=True)


def summarize_trend(df: pd.DataFrame, anomalies: pd.DataFrame, ticker: str) -> TrendSummary:
    """Compute a concise analytical summary from enriched indicator data and detected anomalies."""
    start_close = float(df["Close"].iloc[0])
    latest_close = float(df["Close"].iloc[-1])
    total_return_pct = ((latest_close / start_close) - 1.0) * 100.0
    ann_vol = float(df["daily_return"].dropna().std() * np.sqrt(252.0) * 100.0)

    latest_sma_20 = float(df["sma_20"].iloc[-1])
    latest_sma_50 = float(df["sma_50"].iloc[-1])
    latest_sma_200 = float(df["sma_200"].iloc[-1])
    regime = "BULLISH (SMA20 > SMA50)" if latest_sma_20 > latest_sma_50 else "BEARISH (SMA20 <= SMA50)"

    surges = anomalies[anomalies["anomaly_type"] == "SURGE"]
    drops = anomalies[anomalies["anomaly_type"] == "DROP"]

    largest_surge = float(surges["daily_return"].max() * 100.0) if not surges.empty else 0.0
    largest_drop = float(drops["daily_return"].min() * 100.0) if not drops.empty else 0.0

    return TrendSummary(
        ticker=ticker.upper(),
        start_date=df["Date"].iloc[0].strftime("%Y-%m-%d"),
        end_date=df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        trading_days=int(len(df)),
        start_close=round(start_close, 2),
        latest_close=round(latest_close, 2),
        total_return_pct=round(total_return_pct, 2),
        annualized_volatility_pct=round(ann_vol, 2),
        latest_sma_20=round(latest_sma_20, 2),
        latest_sma_50=round(latest_sma_50, 2),
        latest_sma_200=round(latest_sma_200, 2),
        current_regime=regime,
        golden_cross_count=int((df["crossover_signal"] == 1).sum()),
        death_cross_count=int((df["crossover_signal"] == -1).sum()),
        anomaly_count=int(len(anomalies)),
        surge_count=int(len(surges)),
        drop_count=int(len(drops)),
        largest_surge_pct=round(largest_surge, 2),
        largest_drop_pct=round(largest_drop, 2),
    )
