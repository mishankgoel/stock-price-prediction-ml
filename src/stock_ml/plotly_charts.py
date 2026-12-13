"""Interactive Plotly charts for the Streamlit live dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .model import StockPredictionResult

PALETTE = [
    "#38bdf8",
    "#10b981",
    "#f59e0b",
    "#a78bfa",
    "#f43f5e",
    "#22d3ee",
    "#ec4899",
    "#818cf8",
]

BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(15, 23, 42, 0.0)",
    plot_bgcolor="rgba(15, 23, 42, 0.55)",
    font=dict(color="#e2e8f0", family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
    hovermode="x unified",
    margin=dict(l=16, r=16, t=38, b=88),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.16,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(15, 23, 42, 0.72)",
        bordercolor="rgba(148, 163, 184, 0.2)",
        borderwidth=1,
    ),
)


def _style_axes(fig: go.Figure) -> None:
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
    )


def build_trend_anomaly_figure(
    df: pd.DataFrame,
    anomalies: pd.DataFrame,
    ticker: str,
) -> go.Figure:
    """Build an interactive dual-panel Plotly chart of trends, Bollinger Bands, anomalies, and volume."""
    dates = pd.to_datetime(df["Date"])
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
    )

    # Bollinger Band shaded envelope
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["bb_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="BB Upper",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["bb_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.11)",
            name="Bollinger Bands (20d, ±2σ)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["Close"],
            mode="lines",
            name="Close",
            line=dict(color="#f8fafc", width=2.2),
            hovertemplate="$%{y:.2f}<extra>Close</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["sma_20"],
            mode="lines",
            name="SMA 20",
            line=dict(color="#38bdf8", width=1.4),
            hovertemplate="$%{y:.2f}<extra>SMA 20</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["sma_50"],
            mode="lines",
            name="SMA 50",
            line=dict(color="#f59e0b", width=1.4),
            hovertemplate="$%{y:.2f}<extra>SMA 50</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["sma_200"],
            mode="lines",
            name="SMA 200",
            line=dict(color="#a78bfa", width=1.4, dash="dash"),
            hovertemplate="$%{y:.2f}<extra>SMA 200</extra>",
        ),
        row=1,
        col=1,
    )

    if not anomalies.empty:
        for atype, symbol, color, label in (
            ("SURGE", "triangle-up", "#10b981", "Surge Anomaly"),
            ("DROP", "triangle-down", "#f43f5e", "Drop Anomaly"),
        ):
            subset = anomalies[anomalies["anomaly_type"] == atype]
            if subset.empty:
                continue
            custom = np.column_stack(
                [
                    subset["daily_return"].to_numpy() * 100.0,
                    subset["return_zscore"].to_numpy(),
                    subset["volume_ratio"].to_numpy(),
                ]
            )
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(subset["Date"]),
                    y=subset["Close"],
                    mode="markers",
                    name=f"{label} ({len(subset)})",
                    marker=dict(
                        symbol=symbol,
                        size=11,
                        color=color,
                        line=dict(color="#0b1120", width=1.2),
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{x|%Y-%m-%d}</b><br>"
                        "Close: $%{y:.2f}<br>"
                        "Return: %{customdata[0]:+.2f}%<br>"
                        "Z-Score: %{customdata[1]:+.2f}<br>"
                        "Vol Ratio: %{customdata[2]:.2f}x"
                        "<extra>" + label + "</extra>"
                    ),
                ),
                row=1,
                col=1,
            )

    vol_colors = np.where(df["Close"] >= df["Open"], "rgba(16, 185, 129, 0.65)", "rgba(244, 63, 94, 0.65)")
    fig.add_trace(
        go.Bar(
            x=dates,
            y=df["Volume"] / 1e6,
            name="Volume (M)",
            marker_color=vol_colors,
            showlegend=False,
            hovertemplate="%{y:.2f}M<extra>Volume</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["volume_sma_20"] / 1e6,
            mode="lines",
            name="20d Avg Vol (M)",
            line=dict(color="#94a3b8", width=1.2),
            hovertemplate="%{y:.2f}M<extra>20d Avg Vol</extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **BASE_LAYOUT,
        height=560,
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Vol (M)", row=2, col=1)
    fig.update_xaxes(
        rangeselector=dict(
            bgcolor="rgba(30, 41, 59, 0.85)",
            activecolor="#6366f1",
            font=dict(color="#f8fafc", size=11),
            buttons=[
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="ALL"),
            ],
        ),
        row=1,
        col=1,
    )
    _style_axes(fig)
    return fig


def build_prediction_eval_figure(result: StockPredictionResult) -> go.Figure:
    """Build an interactive Plotly figure for holdout evaluation, residuals, and forward forecast."""
    test_df = result.test_frame
    forecast_df = result.forecast_frame
    test_dates = pd.to_datetime(test_df["Date"])
    best_col = f"pred_{result.best_model_name}"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.70, 0.30],
    )

    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=test_df["Close"],
            mode="lines",
            name="Actual Close",
            line=dict(color="#f8fafc", width=2.4),
            hovertemplate="$%{y:.2f}<extra>Actual</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=test_df["pred_MovingAvgBaseline"],
            mode="lines",
            name="SMA-5 Baseline",
            line=dict(color="#94a3b8", width=1.4, dash="dot"),
            hovertemplate="$%{y:.2f}<extra>SMA-5</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=test_df["pred_RidgeRegression"],
            mode="lines",
            name="Ridge Regression",
            line=dict(color="#38bdf8", width=1.6),
            hovertemplate="$%{y:.2f}<extra>Ridge</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=test_df["pred_RandomForest"],
            mode="lines",
            name="Random Forest",
            line=dict(color="#f59e0b", width=1.6),
            hovertemplate="$%{y:.2f}<extra>Random Forest</extra>",
        ),
        row=1,
        col=1,
    )

    if not forecast_df.empty:
        f_dates = pd.to_datetime(forecast_df["Date"])
        bridge_dates = pd.concat([test_dates.tail(1), f_dates], ignore_index=True)
        bridge_vals = pd.concat(
            [test_df["Close"].tail(1), forecast_df["predicted_close"]],
            ignore_index=True,
        )

        fig.add_trace(
            go.Scatter(
                x=f_dates,
                y=forecast_df["upper_95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f_dates,
                y=forecast_df["lower_95"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.18)",
                name="95% Forecast Band",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=bridge_dates,
                y=bridge_vals,
                mode="lines+markers",
                name=f"{len(f_dates)}d Forecast ({result.best_model_name})",
                line=dict(color="#10b981", width=2.2, dash="dash"),
                marker=dict(size=6, color="#10b981"),
                hovertemplate="$%{y:.2f}<extra>Forecast</extra>",
            ),
            row=1,
            col=1,
        )

    residuals = test_df["Close"] - test_df[best_col]
    res_colors = np.where(residuals >= 0, "rgba(56, 189, 248, 0.78)", "rgba(244, 63, 94, 0.78)")
    fig.add_trace(
        go.Bar(
            x=test_dates,
            y=residuals,
            name="Residuals",
            marker_color=res_colors,
            showlegend=False,
            hovertemplate="$%{y:+.2f}<extra>Residual</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_color="rgba(148, 163, 184, 0.5)", line_width=1, row=2, col=1)

    fig.update_layout(
        **BASE_LAYOUT,
        height=540,
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Residual ($)", row=2, col=1)
    _style_axes(fig)
    return fig


def build_multi_stock_figure(
    enriched_by_ticker: dict[str, pd.DataFrame],
    predictions_by_ticker: dict[str, StockPredictionResult],
) -> go.Figure:
    """Build an interactive side-by-side Plotly comparison of normalized growth and model MAPE."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Normalized Growth (Base = 100)", "Holdout Error Comparison (MAPE %)"),
        horizontal_spacing=0.08,
    )

    tickers = list(enriched_by_ticker.keys())
    for idx, ticker in enumerate(tickers):
        df = enriched_by_ticker[ticker]
        dates = pd.to_datetime(df["Date"])
        norm_price = (df["Close"] / df["Close"].iloc[0]) * 100.0
        color = PALETTE[idx % len(PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=norm_price,
                mode="lines",
                name=f"{ticker} ({norm_price.iloc[-1] - 100:+.1f}%)",
                line=dict(color=color, width=2.0),
                hovertemplate="%{y:.1f}<extra>" + ticker + "</extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=100.0, line_dash="dash", line_color="rgba(148, 163, 184, 0.5)", row=1, col=1)

    model_names = [m.model_name for m in next(iter(predictions_by_ticker.values())).metrics]
    for idx, ticker in enumerate(tickers):
        pred_res = predictions_by_ticker[ticker]
        metric_map = {m.model_name: m.mape_pct for m in pred_res.metrics}
        vals = [metric_map[name] for name in model_names]
        color = PALETTE[idx % len(PALETTE)]
        fig.add_trace(
            go.Bar(
                x=model_names,
                y=vals,
                name=ticker,
                marker_color=color,
                showlegend=False,
                hovertemplate="%{y:.2f}%<extra>" + ticker + "</extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        **BASE_LAYOUT,
        height=460,
        barmode="group",
    )
    fig.update_yaxes(title_text="Indexed Price (Start = 100)", row=1, col=1)
    fig.update_yaxes(title_text="MAPE (%) — Lower is Better", row=1, col=2)
    _style_axes(fig)
    return fig
