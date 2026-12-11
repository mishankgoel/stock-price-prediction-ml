# Stock Price Prediction & Statistical Trend Analysis (`GOOGL` & `MSFT`)

An end-to-end **Python, Machine Learning, Statistical Trend Analysis, and Matplotlib** project that analyzes multi-year daily market data for **Google (`GOOGL`)** and **Microsoft (`MSFT`)**, detects statistical return anomalies, benchmarks ML forecasting models against a Moving Average baseline, and generates publication-ready visualizations and executive reports.

## Key Capabilities

1. **Statistical Trend & Volatility Analysis (`src/stock_ml/analysis.py`)**
   - Computes `SMA_5`, `SMA_20`, `SMA_50`, `SMA_200`, `EMA_20`, **Bollinger Bands (20-day, ±2σ)**, and 20-day annualized volatility.
   - Tracks **Golden Cross / Death Cross** momentum regimes (`SMA_20` vs `SMA_50`).
   - Detects statistical market anomalies (`SURGE` / `DROP`) via a **causal rolling Z-score (`|Z| >= 2.5`)** shifted by 1 trading day so shocks do not contaminate their own baseline.

2. **Leak-Free ML Forecasting (`src/stock_ml/model.py`)**
   - Engineers strictly causal features (`t - 1` lagged prices, returns, moving-average spread ratios, volatility, and intraday range) with zero look-ahead leakage.
   - Uses a **chronological 80/20 train/holdout split** (never random shuffle) and benchmarks **Ridge Regression** and **Random Forest** against a **Moving Average (`SMA_5`) baseline** using **MAE, RMSE, MAPE, R², and Directional Accuracy**.
   - Produces a recursive **5-day forward forecast** with 95% residual confidence intervals.

3. **Matplotlib Visualizations & Executive Reporting (`src/stock_ml/visualizer.py`, `src/stock_ml/pipeline.py`)**
   - Generates trend + Bollinger Band + anomaly + volume charts (`*_trend_anomalies.png`), holdout actual-vs-predicted + residual + forecast charts (`*_prediction_eval.png`), and a normalized `GOOGL` vs `MSFT` comparison + MAPE chart (`comparison_correlation.png`).
   - Outputs structured `outputs/metrics.json` and an executive summary `outputs/report.md`.

## Project Structure

```text
stock-price-prediction-ml/
├── data/                         # Reproducible daily OHLCV datasets (GOOGL.csv, MSFT.csv)
├── src/stock_ml/
│   ├── data_loader.py            # CSV loader, schema validator, synthetic & live Yahoo Finance fetcher
│   ├── analysis.py               # Moving averages, Bollinger Bands, Golden/Death Cross, Z-score anomalies
│   ├── model.py                  # Causal feature engineering, Ridge/RandomForest vs SMA-5 baseline
│   ├── visualizer.py             # Matplotlib multi-panel charts
│   └── pipeline.py               # End-to-end orchestration, JSON metrics, Markdown report
├── tests/test_stock_ml.py        # Pytest unit & integration tests
├── app.py                        # Interactive Streamlit live web dashboard
├── main.py                       # CLI entrypoint
└── requirements.txt
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Launch the interactive live Streamlit web dashboard (opens in browser)
streamlit run app.py

# 2. Run unit & integration tests
pytest -v

# 3. Run CLI pipeline & generate charts + report
python main.py

# 4. Fetch fresh live market data from Yahoo Finance via CLI
python main.py --live --tickers GOOGL MSFT
```

## Consulting & Interview Talking Points

- **Why chronological split instead of `train_test_split(..., shuffle=True)`?** Random shuffling leaks future market regimes into training, artificially inflating accuracy. Time-series models must always be evaluated strictly forward in time.
- **Why benchmark against a `SMA_5` baseline?** In financial time series, naive/moving-average baselines are notoriously hard to beat—explicitly comparing `Ridge` and `RandomForest` against `SMA_5` demonstrates honest model validation.
- **Why shift rolling statistics in anomaly detection?** Computing a Z-score using a window that includes the spike itself inflates the standard deviation and masks real anomalies. Shifting by `t - 1` keeps detection statistically sound.
