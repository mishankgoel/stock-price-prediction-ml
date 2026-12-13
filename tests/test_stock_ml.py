"""Unit and end-to-end tests for stock_ml."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_ml.analysis import compute_technical_indicators, detect_anomalies  # noqa: E402
from stock_ml.data_loader import (  # noqa: E402
    DEFAULT_SPECS,
    generate_synthetic_ohlcv,
    search_yahoo_symbols,
    validate_ohlcv_dataframe,
)
from stock_ml.model import FEATURE_COLUMNS, build_ml_features, train_and_evaluate  # noqa: E402
from stock_ml.pipeline import run_pipeline  # noqa: E402
from stock_ml.plotly_charts import (  # noqa: E402
    build_multi_stock_figure,
    build_prediction_eval_figure,
    build_trend_anomaly_figure,
)


def test_validate_ohlcv_rejects_missing_columns() -> None:
    bad_df = pd.DataFrame({"Date": ["2025-01-01"], "Close": [100.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_ohlcv_dataframe(bad_df, "GOOGL")


def test_technical_indicators_and_moving_averages() -> None:
    df = validate_ohlcv_dataframe(generate_synthetic_ohlcv(DEFAULT_SPECS["GOOGL"], periods=120), "GOOGL")
    enriched = compute_technical_indicators(df)

    expected_sma20 = df["Close"].iloc[0:20].mean()
    assert np.isclose(enriched["sma_20"].iloc[19], expected_sma20, atol=1e-6)
    assert (enriched["bb_upper"].dropna() >= enriched["sma_20"].dropna()).all()
    assert (enriched["bb_lower"].dropna() <= enriched["sma_20"].dropna()).all()


def test_anomaly_detection_flags_injected_shock() -> None:
    dates = pd.bdate_range("2025-01-01", periods=80)
    closes = np.full(80, 100.0) + np.linspace(0, 4, 80)
    # Inject a sharp +15% single-day surge at index 50
    closes[50:] = closes[50:] * 1.15
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": closes * 0.995,
            "High": closes * 1.005,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(80, 1_000_000),
        }
    )
    enriched = compute_technical_indicators(df)
    anomalies = detect_anomalies(enriched, z_threshold=2.5, window=20)

    assert not anomalies.empty
    assert dates[50] in set(pd.to_datetime(anomalies["Date"]))
    row_50 = anomalies[pd.to_datetime(anomalies["Date"]) == dates[50]].iloc[0]
    assert row_50["anomaly_type"] == "SURGE"


def test_feature_engineering_has_zero_target_leakage() -> None:
    df = validate_ohlcv_dataframe(generate_synthetic_ohlcv(DEFAULT_SPECS["MSFT"], periods=150), "MSFT")
    enriched = compute_technical_indicators(df)
    feat_df = build_ml_features(enriched)

    # First row in feat_df must correspond to a date where lag_1 equals previous day's actual Close
    first_date = feat_df["Date"].iloc[0]
    orig_idx = enriched.index[enriched["Date"] == first_date][0]
    assert np.isclose(feat_df["close_lag_1"].iloc[0], enriched["Close"].iloc[orig_idx - 1])
    assert not feat_df[list(FEATURE_COLUMNS)].isna().any().any()


def test_chronological_training_and_forecast() -> None:
    df = validate_ohlcv_dataframe(generate_synthetic_ohlcv(DEFAULT_SPECS["GOOGL"], periods=300), "GOOGL")
    enriched = compute_technical_indicators(df)
    res = train_and_evaluate(enriched, ticker="GOOGL", test_ratio=0.2, forecast_horizon=5)

    assert len(res.metrics) == 3
    assert res.best_model_name in {"RidgeRegression", "RandomForest"}
    assert res.test_frame["Date"].is_monotonic_increasing
    assert len(res.forecast_frame) == 5
    assert (res.forecast_frame["upper_95"] >= res.forecast_frame["predicted_close"]).all()
    assert (res.forecast_frame["lower_95"] <= res.forecast_frame["predicted_close"]).all()


def test_end_to_end_pipeline_creates_charts_and_reports(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    result = run_pipeline(
        tickers=["GOOGL", "MSFT"],
        data_dir=data_dir,
        output_dir=out_dir,
        live=False,
        forecast_horizon=5,
    )

    assert (data_dir / "GOOGL.csv").exists()
    assert (data_dir / "MSFT.csv").exists()
    assert result["report_path"].exists()
    assert result["metrics_path"].exists()

    expected_charts = [
        out_dir / "charts" / "googl_trend_anomalies.png",
        out_dir / "charts" / "googl_prediction_eval.png",
        out_dir / "charts" / "msft_trend_anomalies.png",
        out_dir / "charts" / "msft_prediction_eval.png",
        out_dir / "charts" / "comparison_correlation.png",
    ]
    for chart in expected_charts:
        assert chart.exists() and chart.stat().st_size > 10_000

    metrics = json.loads(result["metrics_path"].read_text(encoding="utf-8"))
    assert set(metrics.keys()) == {"GOOGL", "MSFT"}
    assert len(metrics["GOOGL"]["forecast"]) == 5


def test_multi_brand_and_custom_ticker_support(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    brands = ["GOOGL", "MSFT", "AAPL", "NVDA", "AMZN", "META", "ORCL"]

    result = run_pipeline(
        tickers=brands,
        data_dir=data_dir,
        output_dir=out_dir,
        live=False,
        forecast_horizon=3,
    )

    assert set(result["summaries"].keys()) == set(brands)
    assert result["charts"]["Multi-Stock Comparison"].exists()


def test_search_yahoo_symbols_filters_equities_and_etfs(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "quotes": [
            {"symbol": "RELIANCE.NS", "shortname": "RELIANCE INDUSTRIES LTD", "exchDisp": "NSE", "quoteType": "EQUITY"},
            {"symbol": "BTC-USD", "shortname": "Bitcoin USD", "exchDisp": "CCC", "quoteType": "CRYPTOCURRENCY"},
            {"symbol": "SPY", "shortname": "SPDR S&P 500 ETF", "exchDisp": "NYSEArca", "quoteType": "ETF"},
        ]
    }

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=10: FakeResp())
    results = search_yahoo_symbols("reliance")
    assert [r["symbol"] for r in results] == ["RELIANCE.NS", "SPY"]
    assert results[0]["exchange"] == "NSE"


def test_plotly_chart_builders_return_valid_figures(tmp_path: Path) -> None:
    result = run_pipeline(
        tickers=["GOOGL", "MSFT"],
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        live=False,
        forecast_horizon=5,
    )
    trend_fig = build_trend_anomaly_figure(
        result["enriched"]["GOOGL"],
        result["anomalies"]["GOOGL"],
        "GOOGL",
    )
    eval_fig = build_prediction_eval_figure(result["predictions"]["GOOGL"])
    comp_fig = build_multi_stock_figure(result["enriched"], result["predictions"])

    assert len(trend_fig.data) >= 6
    assert len(eval_fig.data) >= 5
    assert len(comp_fig.data) >= 4

