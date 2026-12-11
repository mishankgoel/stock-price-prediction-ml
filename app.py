"""Interactive Streamlit web dashboard for Stock Price Prediction & Statistical Trend Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_ml.data_loader import search_yahoo_symbols  # noqa: E402
from stock_ml.pipeline import run_pipeline  # noqa: E402

st.set_page_config(
    page_title="Stock Price ML & Trend Dashboard",
    page_icon="📈",
    layout="wide",
)

POPULAR_STOCKS = [
    "GOOGL",
    "MSFT",
    "AAPL",
    "NVDA",
    "AMZN",
    "META",
    "TSLA",
    "NFLX",
    "AMD",
    "ORCL",
    "IBM",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
]


@st.cache_data(show_spinner=False, ttl=900)
def cached_symbol_search(query: str) -> list[dict[str, str]]:
    """Cache Yahoo Finance global brand/ticker search results."""
    return search_yahoo_symbols(query, limit=8)


@st.cache_data(show_spinner=False, ttl=900)
def execute_analysis(
    tickers: tuple[str, ...],
    live: bool,
    horizon: int,
    z_threshold: float,
) -> dict:
    """Run and cache the full trend, anomaly, ML, and chart pipeline."""
    return run_pipeline(
        tickers=list(tickers),
        data_dir=PROJECT_ROOT / "data",
        output_dir=PROJECT_ROOT / "outputs",
        live=live,
        forecast_horizon=horizon,
        z_threshold=z_threshold,
    )


def _add_tickers_to_session(new_tickers: list[str]) -> None:
    current = list(st.session_state.get("selected_tickers", ["GOOGL", "MSFT"]))
    for t in new_tickers:
        clean = t.strip().upper()
        if clean and clean not in current:
            current.append(clean)
    st.session_state["selected_tickers"] = current


def main() -> None:
    st.title("📈 Stock Price Prediction & Statistical Trend Analysis")
    st.caption(
        "Live Yahoo Finance ingestion for any global listed stock • Moving Averages & Bollinger Bands • "
        "Causal Z-Score Anomaly Detection • Ridge & Random Forest vs. SMA-5 Baseline"
    )

    if "selected_tickers" not in st.session_state:
        st.session_state["selected_tickers"] = ["GOOGL", "MSFT"]

    with st.sidebar:
        st.header("Analysis Controls")

        # 1. Global search by company name or ticker (works for US, NSE/BSE India, UK, etc.)
        st.markdown("**1. Search Any Listed Brand / Company**")
        search_query = st.text_input(
            "Search by company name or symbol",
            placeholder="e.g. Reliance, Tata, Apple, Infosys, Sony",
            key="brand_search_input",
        ).strip()

        if search_query:
            try:
                matches = cached_symbol_search(search_query)
                if matches:
                    labels = {
                        f"{m['symbol']} — {m['name']} ({m['exchange']})": m["symbol"]
                        for m in matches
                    }
                    chosen_label = st.selectbox(
                        "Matching Listed Stocks",
                        options=list(labels.keys()),
                        key="brand_search_select",
                    )
                    if st.button("Add Selected Stock", use_container_width=True):
                        _add_tickers_to_session([labels[chosen_label]])
                        st.rerun()
                else:
                    st.caption("No matching equity/ETF symbols found.")
            except RuntimeError:
                st.caption("Live search offline — enter ticker directly below (e.g. RELIANCE.NS).")

        # 2. Direct comma-separated ticker entry (submitting via Enter or button clears input & adds immediately)
        with st.form("direct_add_form", clear_on_submit=True):
            direct_entry = st.text_input(
                "2. Or Type Ticker(s) Directly",
                placeholder="e.g. TCS.NS, AMD, COST",
            ).strip()
            add_direct_clicked = st.form_submit_button("Add Typed Ticker(s)", use_container_width=True)
        if add_direct_clicked and direct_entry:
            parsed = [part.strip().upper() for part in direct_entry.split(",") if part.strip()]
            _add_tickers_to_session(parsed)
            st.rerun()

        # 3. Active ticker multiselect (preserves any custom-added stocks)
        all_options = list(dict.fromkeys([*POPULAR_STOCKS, *st.session_state["selected_tickers"]]))
        tickers = st.multiselect(
            "3. Active Tickers to Analyze",
            options=all_options,
            key="selected_tickers",
        )

        st.divider()
        live_mode = st.toggle(
            "Fetch Live Yahoo Finance Data",
            value=True,
            help="Pulls real daily OHLCV market data from Yahoo Finance for every selected stock.",
        )
        horizon = st.slider("Forecast Horizon (Business Days)", min_value=1, max_value=15, value=5)
        z_threshold = st.slider(
            "Anomaly Z-Score Threshold",
            min_value=1.5,
            max_value=3.5,
            value=2.5,
            step=0.1,
        )
        refresh_clicked = st.button("Run / Refresh Analysis", type="primary", use_container_width=True)
        if refresh_clicked:
            execute_analysis.clear()

    if not tickers:
        st.warning("Select, search, or type at least one stock ticker in the sidebar.")
        return

    with st.spinner("Running statistical analysis, anomaly detection, and ML models..."):
        try:
            result = execute_analysis(
                tickers=tuple(tickers),
                live=live_mode,
                horizon=horizon,
                z_threshold=z_threshold,
            )
        except ValueError as exc:
            st.error(
                f"{exc} Check the symbol spelling or use **Search Any Listed Brand / Company** in the sidebar."
            )
            return
        except RuntimeError as exc:
            if live_mode:
                st.warning(
                    f"Live Yahoo Finance fetch unavailable ({exc}). Using local datasets instead."
                )
                result = execute_analysis(
                    tickers=tuple(tickers),
                    live=False,
                    horizon=horizon,
                    z_threshold=z_threshold,
                )
            else:
                st.error(f"Could not load data ({exc}).")
                return

    summaries = result["summaries"]
    predictions = result["predictions"]
    anomalies_map = result["anomalies"]
    charts = result["charts"]

    # KPI Rows (one bordered card per ticker; clean sub-captions prevent truncation and stray arrows)
    st.subheader("Market & Model Snapshot")
    for raw_ticker in tickers:
        ticker = raw_ticker.upper()
        summary = summaries[ticker]
        pred = predictions[ticker]
        best = next(m for m in pred.metrics if m.model_name == pred.best_model_name)
        regime_short = summary.current_regime.split()[0]
        with st.container(border=True):
            st.markdown(f"**{ticker}** ({summary.start_date} to {summary.end_date})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latest Close", f"${summary.latest_close:.2f}", f"{summary.total_return_pct:+.2f}%")
            m2.metric("Model MAPE", f"{best.mape_pct:.2f}%")
            m2.caption(f"Best: {best.model_name}")
            m3.metric("Dir. Accuracy", f"{best.directional_accuracy_pct:.1f}%")
            m3.caption(f"R² {best.r2:.3f}")
            m4.metric("Anomalies", str(summary.anomaly_count))
            m4.caption(f"Regime: {regime_short}")

    st.divider()

    tab_trends, tab_models, tab_compare, tab_report = st.tabs(
        [
            "Trend & Anomalies",
            "ML Evaluation & Forecast",
            "Multi-Stock Comparison",
            "Executive Report & Downloads",
        ]
    )

    with tab_trends:
        for raw_ticker in tickers:
            ticker = raw_ticker.upper()
            st.markdown(f"#### {ticker} — Moving Averages, Bollinger Bands & Anomalies")
            st.image(str(charts[f"{ticker} Trend & Anomalies"]), use_container_width=True)

            anom_df = anomalies_map[ticker].copy()
            if not anom_df.empty:
                anom_df["Date"] = pd.to_datetime(anom_df["Date"]).dt.strftime("%Y-%m-%d")
                anom_df["Daily Return (%)"] = (anom_df["daily_return"] * 100).round(2)
                anom_df["Z-Score"] = anom_df["return_zscore"].round(2)
                anom_df["Volume Ratio"] = anom_df["volume_ratio"].round(2)
                display_cols = [
                    "Date",
                    "anomaly_type",
                    "Close",
                    "Daily Return (%)",
                    "Z-Score",
                    "Volume Ratio",
                    "reason",
                ]
                st.dataframe(
                    anom_df[display_cols].sort_values("Date", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_models:
        for raw_ticker in tickers:
            ticker = raw_ticker.upper()
            pred = predictions[ticker]
            st.markdown(f"#### {ticker} — Holdout Evaluation & {horizon}-Day Forecast")
            st.image(str(charts[f"{ticker} Prediction & Evaluation"]), use_container_width=True)

            st.markdown("**Model Benchmark (Chronological 80/20 Holdout)**")
            metrics_df = pd.DataFrame([m.to_dict() for m in pred.metrics]).rename(
                columns={
                    "model_name": "Model",
                    "mae": "MAE ($)",
                    "rmse": "RMSE ($)",
                    "mape_pct": "MAPE (%)",
                    "r2": "R²",
                    "directional_accuracy_pct": "Dir. Acc (%)",
                }
            )
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

            st.markdown(f"**{horizon}-Day Forecast ({pred.best_model_name})**")
            fc_df = pred.forecast_frame.copy()
            fc_df["Date"] = pd.to_datetime(fc_df["Date"]).dt.strftime("%Y-%m-%d")
            fc_display = fc_df.rename(
                columns={
                    "predicted_close": "Predicted Close ($)",
                    "lower_95": "95% Lower ($)",
                    "upper_95": "95% Upper ($)",
                }
            )
            st.dataframe(fc_display, use_container_width=True, hide_index=True)
            st.download_button(
                label=f"Download {ticker} Forecast CSV",
                data=fc_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{ticker.lower()}_forecast.csv",
                mime="text/csv",
            )

    with tab_compare:
        if len(tickers) >= 2 and "Multi-Stock Comparison" in charts:
            st.image(str(charts["Multi-Stock Comparison"]), use_container_width=True)
            summary_df = pd.DataFrame([summaries[t.upper()].to_dict() for t in tickers])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Select at least 2 tickers in the sidebar to view side-by-side normalization and correlation."
            )

    with tab_report:
        report_text = Path(result["report_path"]).read_text(encoding="utf-8")
        metrics_text = Path(result["metrics_path"]).read_text(encoding="utf-8")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Executive Report (Markdown)",
            data=report_text.encode("utf-8"),
            file_name="stock_analysis_report.md",
            mime="text/markdown",
        )
        dl2.download_button(
            "Download Metrics Payload (JSON)",
            data=metrics_text.encode("utf-8"),
            file_name="metrics.json",
            mime="application/json",
        )
        st.markdown(report_text)


if __name__ == "__main__":
    main()
