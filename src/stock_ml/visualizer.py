"""Matplotlib visualizations for trend analysis, anomalies, model evaluation, and comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .model import StockPredictionResult

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
    }
)


def _format_date_axis(ax: plt.Axes, span_days: int | None = None) -> None:
    if span_days is not None and span_days <= 200:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def plot_trend_and_anomalies(
    df: pd.DataFrame,
    anomalies: pd.DataFrame,
    ticker: str,
    out_path: Path,
) -> Path:
    """Plot Close price, Moving Averages, Bollinger Bands, anomaly spikes/drops, and Volume."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_price, ax_vol) = plt.subplots(
        2,
        1,
        figsize=(12, 7.2),
        gridspec_kw={"height_ratios": [3.2, 1.0]},
        sharex=True,
    )

    dates = pd.to_datetime(df["Date"])
    ax_price.plot(dates, df["Close"], label="Close Price", color="#0f172a", linewidth=1.6, zorder=3)
    ax_price.plot(dates, df["sma_20"], label="SMA 20", color="#2563eb", linewidth=1.2, alpha=0.9)
    ax_price.plot(dates, df["sma_50"], label="SMA 50", color="#f59e0b", linewidth=1.2, alpha=0.9)
    ax_price.plot(
        dates,
        df["sma_200"],
        label="SMA 200",
        color="#7c3aed",
        linewidth=1.2,
        linestyle="--",
        alpha=0.85,
    )

    ax_price.fill_between(
        dates,
        df["bb_lower"],
        df["bb_upper"],
        color="#93c5fd",
        alpha=0.18,
        label="Bollinger Bands (20d, ±2σ)",
    )

    if not anomalies.empty:
        surges = anomalies[anomalies["anomaly_type"] == "SURGE"]
        drops = anomalies[anomalies["anomaly_type"] == "DROP"]
        if not surges.empty:
            ax_price.scatter(
                pd.to_datetime(surges["Date"]),
                surges["Close"],
                marker="^",
                s=75,
                color="#16a34a",
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
                label=f"Anomaly Surge ({len(surges)})",
            )
        if not drops.empty:
            ax_price.scatter(
                pd.to_datetime(drops["Date"]),
                drops["Close"],
                marker="v",
                s=75,
                color="#dc2626",
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
                label=f"Anomaly Drop ({len(drops)})",
            )

    ax_price.set_title(
        f"{ticker} — Historical Trend, Moving Averages & Statistical Anomalies",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_price.set_ylabel("Price ($)")
    ax_price.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.9)

    up_days = df["Close"] >= df["Open"]
    bar_colors = np.where(up_days, "#22c55e", "#ef4444")
    ax_vol.bar(dates, df["Volume"] / 1e6, color=bar_colors, alpha=0.6, width=1.1)
    ax_vol.plot(
        dates,
        df["volume_sma_20"] / 1e6,
        color="#1e293b",
        linewidth=1.0,
        label="20d Avg Volume",
    )
    ax_vol.set_ylabel("Volume (M)")
    ax_vol.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    _format_date_axis(ax_vol)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_prediction_evaluation(
    result: StockPredictionResult,
    out_path: Path,
) -> Path:
    """Plot holdout actual vs predicted prices, 5-day forecast band, and model residuals."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    test_df = result.test_frame
    forecast_df = result.forecast_frame
    test_dates = pd.to_datetime(test_df["Date"])
    best_col = f"pred_{result.best_model_name}"

    fig, (ax_pred, ax_res) = plt.subplots(
        2,
        1,
        figsize=(12, 7.0),
        gridspec_kw={"height_ratios": [2.8, 1.1]},
    )

    ax_pred.plot(test_dates, test_df["Close"], label="Actual Close", color="#0f172a", linewidth=1.8)
    ax_pred.plot(
        test_dates,
        test_df["pred_MovingAvgBaseline"],
        label="SMA-5 Baseline",
        color="#94a3b8",
        linestyle=":",
        linewidth=1.4,
    )
    ax_pred.plot(
        test_dates,
        test_df["pred_RidgeRegression"],
        label="Ridge Regression",
        color="#2563eb",
        linewidth=1.3,
        alpha=0.9,
    )
    ax_pred.plot(
        test_dates,
        test_df["pred_RandomForest"],
        label="Random Forest",
        color="#d97706",
        linewidth=1.3,
        alpha=0.9,
    )

    if not forecast_df.empty:
        f_dates = pd.to_datetime(forecast_df["Date"])
        # Connect last actual test point to first forecast point visually
        bridge_dates = pd.concat([test_dates.tail(1), f_dates], ignore_index=True)
        bridge_vals = pd.concat(
            [test_df["Close"].tail(1), forecast_df["predicted_close"]], ignore_index=True
        )
        ax_pred.plot(
            bridge_dates,
            bridge_vals,
            color="#16a34a",
            linestyle="--",
            marker="o",
            markersize=4,
            linewidth=1.6,
            label=f"{len(f_dates)}d Forecast ({result.best_model_name})",
        )
        ax_pred.fill_between(
            f_dates,
            forecast_df["lower_95"],
            forecast_df["upper_95"],
            color="#86efac",
            alpha=0.35,
            label="95% Forecast Band",
        )

    best_metric = next(m for m in result.metrics if m.model_name == result.best_model_name)
    metrics_text = (
        f"Best ML Model: {best_metric.model_name}\n"
        f"MAE: ${best_metric.mae:.2f} | RMSE: ${best_metric.rmse:.2f}\n"
        f"MAPE: {best_metric.mape_pct:.2f}% | R²: {best_metric.r2:.3f}\n"
        f"Dir. Acc: {best_metric.directional_accuracy_pct:.1f}%"
    )
    ax_pred.text(
        0.015,
        0.96,
        metrics_text,
        transform=ax_pred.transAxes,
        va="top",
        fontsize=8.8,
        parse_math=False,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    span_days = int((test_dates.iloc[-1] - test_dates.iloc[0]).days)
    ax_pred.set_title(
        f"{result.ticker} — Chronological Holdout Evaluation & {len(forecast_df)}-Day Forecast",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_pred.set_ylabel("Price ($)")
    ax_pred.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.9)
    _format_date_axis(ax_pred, span_days=span_days)

    residuals = test_df["Close"] - test_df[best_col]
    res_colors = np.where(residuals >= 0, "#3b82f6", "#ef4444")
    ax_res.bar(test_dates, residuals, color=res_colors, alpha=0.7, width=1.1)
    ax_res.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax_res.set_title(f"Prediction Residuals (Actual − {result.best_model_name})", fontsize=10)
    ax_res.set_ylabel("Error ($)")
    _format_date_axis(ax_res, span_days=span_days)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_multi_stock_comparison(
    enriched_by_ticker: dict[str, pd.DataFrame],
    predictions_by_ticker: dict[str, StockPredictionResult],
    out_path: Path,
) -> Path:
    """Plot normalized GOOGL vs MSFT performance and side-by-side model MAPE comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_norm, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    colors = [
        "#2563eb",
        "#16a34a",
        "#d97706",
        "#7c3aed",
        "#dc2626",
        "#0891b2",
        "#db2777",
        "#4f46e5",
    ]

    # Left: Normalized price index (Base = 100)
    merged_returns = pd.DataFrame()
    for idx, (ticker, df) in enumerate(enriched_by_ticker.items()):
        dates = pd.to_datetime(df["Date"])
        norm_price = (df["Close"] / df["Close"].iloc[0]) * 100.0
        ax_norm.plot(
            dates,
            norm_price,
            label=f"{ticker} ({norm_price.iloc[-1] - 100:+.1f}%)",
            color=colors[idx % len(colors)],
            linewidth=1.5,
        )
        merged_returns[ticker] = df.set_index("Date")["daily_return"]

    tickers = list(enriched_by_ticker.keys())
    if len(tickers) >= 2:
        corr = merged_returns[tickers[:2]].dropna().corr().iloc[0, 1]
        ax_norm.text(
            0.03,
            0.94,
            f"Daily Return Correlation ({tickers[0]}/{tickers[1]}): {corr:.2f}",
            transform=ax_norm.transAxes,
            va="top",
            fontsize=8.6,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    ax_norm.axhline(100.0, color="#64748b", linestyle="--", linewidth=0.9)
    ax_norm.set_title("Normalized Market Performance (Base = 100)", fontsize=11.5, fontweight="bold")
    ax_norm.set_ylabel("Indexed Price (Start = 100)")
    ax_norm.legend(
        loc="upper left" if len(tickers) > 3 else "lower right",
        bbox_to_anchor=(0.0, 0.85) if len(tickers) > 3 else None,
        ncol=2 if len(tickers) > 3 else 1,
        fontsize=8,
        frameon=True,
        facecolor="white",
    )
    _format_date_axis(ax_norm)

    # Right: Model MAPE comparison across tickers
    model_names = [m.model_name for m in next(iter(predictions_by_ticker.values())).metrics]
    x = np.arange(len(model_names))
    bar_width = min(0.34, 0.78 / max(1, len(tickers)))

    for idx, ticker in enumerate(tickers):
        pred_res = predictions_by_ticker[ticker]
        metric_map = {m.model_name: m.mape_pct for m in pred_res.metrics}
        vals = [metric_map[name] for name in model_names]
        offset = (idx - (len(tickers) - 1) / 2.0) * bar_width
        bars = ax_bar.bar(
            x + offset,
            vals,
            width=bar_width,
            label=ticker,
            color=colors[idx % len(colors)],
            alpha=0.88,
        )
        if len(tickers) <= 3:
            for bar in bars:
                height = bar.get_height()
                ax_bar.annotate(
                    f"{height:.2f}%",
                    xy=(bar.get_x() + bar.get_width() / 2.0, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(model_names, rotation=10)
    ax_bar.set_ylabel("Holdout MAPE (%) — Lower is Better")
    ax_bar.set_title("Model Error Comparison (Holdout MAPE %)", fontsize=11.5, fontweight="bold")
    ax_bar.legend(ncol=min(3, len(tickers)), fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
