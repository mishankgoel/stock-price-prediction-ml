"""Interactive Streamlit web dashboard for Stock Price Prediction & Statistical Trend Analysis."""

from __future__ import annotations

import html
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
from stock_ml.plotly_charts import (  # noqa: E402
    build_multi_stock_figure,
    build_prediction_eval_figure,
    build_trend_anomaly_figure,
)

st.set_page_config(
    page_title="QuantPulse • Stock ML & Trend Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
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


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.6rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.18) 0%, rgba(16, 185, 129, 0.10) 55%, rgba(15, 23, 42, 0.85) 100%);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #818cf8;
            margin-bottom: 6px;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 6px 0;
            line-height: 1.2;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #94a3b8;
            margin: 0 0 12px 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #cbd5e1;
        }
        .pill-live {
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.4);
            background: rgba(16, 185, 129, 0.12);
        }
        .kpi-card {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(15, 23, 42, 0.72) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .kpi-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            padding-bottom: 10px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        }
        .kpi-ticker {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: 0.02em;
        }
        .kpi-dates {
            font-size: 0.8rem;
            color: #94a3b8;
            margin-left: 8px;
            font-weight: 400;
        }
        .regime-badge {
            font-size: 0.74rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.05em;
        }
        .regime-bull {
            color: #34d399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .regime-bear {
            color: #fb7185;
            background: rgba(244, 63, 94, 0.14);
            border: 1px solid rgba(244, 63, 94, 0.35);
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
        }
        @media (max-width: 780px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 3px;
        }
        .delta-up {
            color: #34d399;
            font-weight: 600;
        }
        .delta-down {
            color: #fb7185;
            font-weight: 600;
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
            padding: 10px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def _render_kpi_card(ticker: str, summary: object, pred: object) -> None:
    best = next(m for m in pred.metrics if m.model_name == pred.best_model_name)
    regime_short = summary.current_regime.split()[0]
    regime_cls = "regime-bull" if regime_short == "BULLISH" else "regime-bear"
    ret_cls = "delta-up" if summary.total_return_pct >= 0 else "delta-down"
    ret_arrow = "▲" if summary.total_return_pct >= 0 else "▼"

    card_html = f"""
    <div class="kpi-card">
      <div class="kpi-header">
        <div>
          <span class="kpi-ticker">{html.escape(ticker)}</span>
          <span class="kpi-dates">{html.escape(summary.start_date)} → {html.escape(summary.end_date)} ({summary.trading_days}d)</span>
        </div>
        <span class="regime-badge {regime_cls}">{html.escape(regime_short)}</span>
      </div>
      <div class="kpi-grid">
        <div>
          <div class="kpi-label">Latest Close</div>
          <div class="kpi-value">${summary.latest_close:.2f}</div>
          <div class="kpi-sub"><span class="{ret_cls}">{ret_arrow} {summary.total_return_pct:+.2f}%</span> period return</div>
        </div>
        <div>
          <div class="kpi-label">Winning Model MAPE</div>
          <div class="kpi-value">{best.mape_pct:.2f}%</div>
          <div class="kpi-sub">Model: {html.escape(best.model_name)}</div>
        </div>
        <div>
          <div class="kpi-label">Directional Acc.</div>
          <div class="kpi-value">{best.directional_accuracy_pct:.1f}%</div>
          <div class="kpi-sub">Holdout R² {best.r2:.3f} • MAE ${best.mae:.2f}</div>
        </div>
        <div>
          <div class="kpi-label">Anomalies &amp; Risk</div>
          <div class="kpi-value">{summary.anomaly_count}</div>
          <div class="kpi-sub">{summary.surge_count} surges • {summary.drop_count} drops • Vol {summary.annualized_volatility_pct:.1f}%</div>
        </div>
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    _inject_custom_css()

    if "selected_tickers" not in st.session_state:
        st.session_state["selected_tickers"] = ["GOOGL", "MSFT"]

    with st.sidebar:
        st.markdown("### ⚡ QuantPulse Controls")
        st.caption("Search any global exchange (NASDAQ, NYSE, NSE, BSE, LSE) or select presets.")

        st.markdown("**1. Search Any Listed Brand**")
        search_query = st.text_input(
            "Search by company name or symbol",
            placeholder="e.g. Reliance, Tata, Apple, Infosys",
            key="brand_search_input",
            label_visibility="collapsed",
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

        st.markdown("**2. Or Type Ticker(s) Directly**")
        with st.form("direct_add_form", clear_on_submit=True):
            direct_entry = st.text_input(
                "Type comma-separated symbols",
                placeholder="e.g. TCS.NS, AMD, COST",
                label_visibility="collapsed",
            ).strip()
            add_direct_clicked = st.form_submit_button("Add Typed Ticker(s)", use_container_width=True)
        if add_direct_clicked and direct_entry:
            parsed = [part.strip().upper() for part in direct_entry.split(",") if part.strip()]
            _add_tickers_to_session(parsed)
            st.rerun()

        all_options = list(dict.fromkeys([*POPULAR_STOCKS, *st.session_state["selected_tickers"]]))
        tickers = st.multiselect(
            "3. Active Tickers",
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

    used_live_data = live_mode
    if not tickers:
        st.markdown(
            """
            <div class="hero-banner">
              <div class="hero-eyebrow">Live Quant &amp; ML Terminal</div>
              <div class="hero-title">Stock Price Prediction &amp; Statistical Trend Analysis</div>
              <div class="hero-sub">Select, search, or enter at least one stock ticker in the sidebar to begin.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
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
                f"{exc} Check the symbol spelling or use **Search Any Listed Brand** in the sidebar."
            )
            return
        except RuntimeError as exc:
            used_live_data = False
            if live_mode:
                st.info(
                    f"Live Yahoo Finance lookup unavailable here ({exc}). Displaying cached local market datasets."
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

    mode_pill_class = "status-pill pill-live" if used_live_data else "status-pill"
    mode_label = "● LIVE YAHOO FINANCE" if used_live_data else "● LOCAL DATASET"
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-eyebrow">Live Quant &amp; ML Terminal</div>
          <div class="hero-title">Stock Price Prediction &amp; Statistical Trend Analysis</div>
          <div class="hero-sub">
            Moving Averages &amp; Bollinger Bands • Causal Z-Score Anomalies • Ridge &amp; Random Forest vs. SMA-5 Baseline
          </div>
          <div class="pill-row">
            <span class="{mode_pill_class}">{mode_label}</span>
            <span class="status-pill">Active Tickers: {len(tickers)}</span>
            <span class="status-pill">Forecast Horizon: {horizon}d</span>
            <span class="status-pill">Anomaly Cutoff: |Z| ≥ {z_threshold:.1f}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    enriched_map = result["enriched"]
    summaries = result["summaries"]
    predictions = result["predictions"]
    anomalies_map = result["anomalies"]
    charts = result["charts"]

    st.subheader("Market & Model Snapshot")
    for raw_ticker in tickers:
        ticker = raw_ticker.upper()
        _render_kpi_card(ticker, summaries[ticker], predictions[ticker])

    tab_trends, tab_models, tab_compare, tab_report = st.tabs(
        [
            "📊 Trend & Anomalies",
            "🤖 ML Evaluation & Forecast",
            "⚖️ Multi-Stock Comparison",
            "📄 Executive Report & Exports",
        ]
    )

    with tab_trends:
        for raw_ticker in tickers:
            ticker = raw_ticker.upper()
            st.markdown(f"#### {ticker} — Price Trend, Moving Averages & Anomalies")
            fig = build_trend_anomaly_figure(enriched_map[ticker], anomalies_map[ticker], ticker)
            st.plotly_chart(fig, use_container_width=True)

            anom_df = anomalies_map[ticker].copy()
            if not anom_df.empty:
                with st.expander(f"View {ticker} Detected Anomalies ({len(anom_df)} events)", expanded=False):
                    anom_df["Date"] = pd.to_datetime(anom_df["Date"]).dt.strftime("%Y-%m-%d")
                    anom_df["Daily Return (%)"] = (anom_df["daily_return"] * 100).round(2)
                    anom_df["Z-Score"] = anom_df["return_zscore"].round(2)
                    anom_df["Volume Ratio"] = anom_df["volume_ratio"].round(2)
                    anom_view = anom_df[
                        ["Date", "anomaly_type", "Close", "Daily Return (%)", "Z-Score", "Volume Ratio", "reason"]
                    ].rename(columns={"anomaly_type": "Type", "reason": "Driver"})
                    st.dataframe(
                        anom_view.sort_values("Date", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Close": st.column_config.NumberColumn(format="$%.2f"),
                            "Daily Return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
                        },
                    )

    with tab_models:
        for raw_ticker in tickers:
            ticker = raw_ticker.upper()
            pred = predictions[ticker]
            st.markdown(f"#### {ticker} — Chronological Holdout Evaluation & {horizon}-Day Forecast")
            fig = build_prediction_eval_figure(pred)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"**{ticker} — Model Benchmark (Chronological 80/20 Holdout)**")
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
            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "MAE ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "RMSE ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "R²": st.column_config.NumberColumn(format="%.4f"),
                    "Dir. Acc (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

            st.markdown(f"**{ticker} — {horizon}-Day Forecast ({pred.best_model_name})**")
            fc_df = pred.forecast_frame.copy()
            fc_df["Date"] = pd.to_datetime(fc_df["Date"]).dt.strftime("%Y-%m-%d")
            fc_display = fc_df.rename(
                columns={
                    "predicted_close": "Predicted Close ($)",
                    "lower_95": "95% Lower ($)",
                    "upper_95": "95% Upper ($)",
                }
            )
            st.dataframe(
                fc_display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Predicted Close ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "95% Lower ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "95% Upper ($)": st.column_config.NumberColumn(format="$%.2f"),
                },
            )
            st.download_button(
                label=f"Download {ticker} Forecast CSV",
                data=fc_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{ticker.lower()}_forecast.csv",
                mime="text/csv",
            )
            st.divider()

    with tab_compare:
        if len(tickers) >= 2:
            st.markdown("#### Multi-Stock Relative Performance & Model Accuracy")
            comp_fig = build_multi_stock_figure(
                {t.upper(): enriched_map[t.upper()] for t in tickers},
                {t.upper(): predictions[t.upper()] for t in tickers},
            )
            st.plotly_chart(comp_fig, use_container_width=True)
            summary_df = pd.DataFrame([summaries[t.upper()].to_dict() for t in tickers])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Select at least 2 tickers in the sidebar to view side-by-side normalization and model comparison."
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
            use_container_width=True,
        )
        dl2.download_button(
            "Download Metrics Payload (JSON)",
            data=metrics_text.encode("utf-8"),
            file_name="metrics.json",
            mime="application/json",
            use_container_width=True,
        )
        with st.expander("High-DPI Static Matplotlib Charts (PNG Exports)", expanded=False):
            for label, chart_path in charts.items():
                st.markdown(f"**{label}**")
                st.image(str(chart_path), use_container_width=True)
        st.markdown(report_text)


if __name__ == "__main__":
    main()
