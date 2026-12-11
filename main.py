"""CLI entrypoint for the Stock Price Prediction & Statistical Trend Analysis project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_ml.pipeline import run_pipeline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forecast stock prices (GOOGL, MSFT) using ML and Moving Average trend analysis."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["GOOGL", "MSFT"],
        help="Ticker symbols to analyze (default: GOOGL MSFT)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory holding CSV datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory for Matplotlib charts, metrics.json, and report.md",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Number of future business days to forecast (default: 5)",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=2.5,
        help="Rolling return Z-score threshold for anomaly detection (default: 2.5)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch fresh daily OHLCV market data from Yahoo Finance instead of bundled CSVs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_pipeline(
        tickers=args.tickers,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        live=args.live,
        forecast_horizon=args.horizon,
        z_threshold=args.z_threshold,
    )

    print("=== Stock Price Prediction & Trend Analysis Complete ===")
    for ticker, summary in result["summaries"].items():
        pred = result["predictions"][ticker]
        best = next(m for m in pred.metrics if m.model_name == pred.best_model_name)
        print(
            f"[{ticker}] Return: {summary.total_return_pct:+.2f}% | "
            f"Anomalies: {summary.anomaly_count} | "
            f"Best Model: {best.model_name} (MAE=${best.mae:.2f}, MAPE={best.mape_pct:.2f}%, DirAcc={best.directional_accuracy_pct:.1f}%)"
        )
    print(f"Report: {result['report_path']}")
    print(f"Metrics: {result['metrics_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
