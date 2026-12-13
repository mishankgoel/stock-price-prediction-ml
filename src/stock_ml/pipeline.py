"""End-to-end orchestration pipeline for stock trend analysis, ML forecasting, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .analysis import TrendSummary, compute_technical_indicators, detect_anomalies, summarize_trend
from .data_loader import load_stock_data
from .model import StockPredictionResult, train_and_evaluate
from .visualizer import (
    plot_multi_stock_comparison,
    plot_prediction_evaluation,
    plot_trend_and_anomalies,
)


def render_markdown_report(
    summaries: dict[str, TrendSummary],
    anomalies_map: dict[str, pd.DataFrame],
    predictions: dict[str, StockPredictionResult],
    chart_paths: dict[str, Path],
) -> str:
    """Generate an executive Markdown report summarizing trends, anomalies, and ML evaluation."""
    lines: list[str] = [
        "# Stock Price Prediction & Statistical Trend Analysis Report",
        "",
        "## 1. Executive Market Summary",
        "",
        "| Ticker | Period | Start Close | Latest Close | Total Return | Ann. Volatility | Regime | Anomalies |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]

    for ticker, s in summaries.items():
        lines.append(
            f"| **{ticker}** | {s.start_date} to {s.end_date} | ${s.start_close:.2f} | "
            f"${s.latest_close:.2f} | {s.total_return_pct:+.2f}% | {s.annualized_volatility_pct:.2f}% | "
            f"{s.current_regime} | {s.anomaly_count} ({s.surge_count} surges, {s.drop_count} drops) |"
        )

    lines.extend(["", "## 2. Model Evaluation (Chronological Holdout Set)", ""])
    lines.append("| Ticker | Model | MAE ($) | RMSE ($) | MAPE (%) | R² | Directional Acc. |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    for ticker, pred in predictions.items():
        for m in pred.metrics:
            tag = " *(Best)*" if m.model_name == pred.best_model_name else ""
            lines.append(
                f"| {ticker} | {m.model_name}{tag} | ${m.mae:.2f} | ${m.rmse:.2f} | "
                f"{m.mape_pct:.2f}% | {m.r2:.4f} | {m.directional_accuracy_pct:.1f}% |"
            )

    lines.extend(["", "## 3. Forward Forecast & Notable Anomalies", ""])
    for ticker, pred in predictions.items():
        lines.append(f"### {ticker} ({pred.best_model_name} — Next {len(pred.forecast_frame)} Business Days)")
        lines.append("")
        lines.append("| Date | Predicted Close | 95% Lower | 95% Upper |")
        lines.append("|---|---:|---:|---:|")
        for _, row in pred.forecast_frame.iterrows():
            date_str = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d")
            lines.append(
                f"| {date_str} | ${row['predicted_close']:.2f} | ${row['lower_95']:.2f} | ${row['upper_95']:.2f} |"
            )

        anom = anomalies_map[ticker]
        if not anom.empty:
            top_anom = anom.reindex(anom["return_zscore"].abs().sort_values(ascending=False).index).head(4)
            lines.append("")
            lines.append("**Top Statistical Anomalies (`|Z| >= 2.5`):**")
            for _, a in top_anom.iterrows():
                d = pd.to_datetime(a["Date"]).strftime("%Y-%m-%d")
                lines.append(
                    f"- `{d}` **{a['anomaly_type']}**: {a['daily_return'] * 100:+.2f}% "
                    f"(Close ${a['Close']:.2f}, Z-score `{a['return_zscore']:+.2f}`, "
                    f"Vol Ratio `{a['volume_ratio']:.2f}x`)"
                )
        lines.append("")

    lines.extend(["## 4. Generated Visualizations", ""])
    for label, path in chart_paths.items():
        lines.append(f"- **{label}:** `{path.as_posix()}`")
    lines.append("")
    return "\n".join(lines)


def run_pipeline(
    tickers: list[str],
    data_dir: Path,
    output_dir: Path,
    live: bool = False,
    forecast_horizon: int = 5,
    z_threshold: float = 2.5,
) -> dict:
    """Execute the full data -> indicators -> anomaly -> ML -> charts -> report pipeline."""
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    enriched_map: dict[str, pd.DataFrame] = {}
    anomalies_map: dict[str, pd.DataFrame] = {}
    summaries: dict[str, TrendSummary] = {}
    predictions: dict[str, StockPredictionResult] = {}
    chart_paths: dict[str, Path] = {}

    for raw_ticker in tickers:
        ticker = raw_ticker.upper()
        raw_df = load_stock_data(ticker, data_dir=data_dir, live=live)
        enriched = compute_technical_indicators(raw_df)
        anomalies = detect_anomalies(enriched, z_threshold=z_threshold)
        summary = summarize_trend(enriched, anomalies, ticker)
        pred_result = train_and_evaluate(enriched, ticker=ticker, forecast_horizon=forecast_horizon)

        enriched_map[ticker] = enriched
        anomalies_map[ticker] = anomalies
        summaries[ticker] = summary
        predictions[ticker] = pred_result

        trend_chart = plot_trend_and_anomalies(
            enriched,
            anomalies,
            ticker=ticker,
            out_path=charts_dir / f"{ticker.lower()}_trend_anomalies.png",
        )
        eval_chart = plot_prediction_evaluation(
            pred_result,
            out_path=charts_dir / f"{ticker.lower()}_prediction_eval.png",
        )
        chart_paths[f"{ticker} Trend & Anomalies"] = trend_chart
        chart_paths[f"{ticker} Prediction & Evaluation"] = eval_chart

    if len(tickers) >= 2:
        comp_chart = plot_multi_stock_comparison(
            enriched_map,
            predictions,
            out_path=charts_dir / "comparison_correlation.png",
        )
        chart_paths["Multi-Stock Comparison"] = comp_chart

    report_md = render_markdown_report(summaries, anomalies_map, predictions, chart_paths)
    report_path = output_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")

    metrics_payload = {
        ticker: {
            "summary": summaries[ticker].to_dict(),
            "best_model": predictions[ticker].best_model_name,
            "models": [m.to_dict() for m in predictions[ticker].metrics],
            "forecast": [
                {
                    "date": pd.to_datetime(row["Date"]).strftime("%Y-%m-%d"),
                    "predicted_close": float(row["predicted_close"]),
                    "lower_95": float(row["lower_95"]),
                    "upper_95": float(row["upper_95"]),
                }
                for _, row in predictions[ticker].forecast_frame.iterrows()
            ],
        }
        for ticker in summaries
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return {
        "enriched": enriched_map,
        "summaries": summaries,
        "predictions": predictions,
        "anomalies": anomalies_map,
        "charts": chart_paths,
        "report_path": report_path,
        "metrics_path": metrics_path,
    }
