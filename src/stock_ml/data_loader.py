"""Market data loading, validation, and deterministic sample dataset generation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


@dataclass(frozen=True)
class SyntheticStockSpec:
    """Parameters used to generate reproducible multi-year market data."""

    ticker: str
    start_price: float
    annual_drift: float
    annual_volatility: float
    base_volume: int
    seed: int
    shocks: tuple[tuple[int, float], ...]


DEFAULT_SPECS: dict[str, SyntheticStockSpec] = {
    "GOOGL": SyntheticStockSpec(
        ticker="GOOGL",
        start_price=138.0,
        annual_drift=0.22,
        annual_volatility=0.24,
        base_volume=26_000_000,
        seed=101,
        shocks=(
            (65, 0.088),   # Earnings beat surge
            (142, -0.072), # Regulatory headline pullback
            (245, 0.069),  # AI cloud momentum rally
            (340, -0.064), # Broad tech correction
            (448, 0.078),  # Strong ad & cloud quarter
        ),
    ),
    "MSFT": SyntheticStockSpec(
        ticker="MSFT",
        start_price=372.0,
        annual_drift=0.19,
        annual_volatility=0.20,
        base_volume=21_500_000,
        seed=202,
        shocks=(
            (72, 0.064),   # Enterprise AI growth surge
            (158, -0.058), # CapEx guidance dip
            (255, 0.062),  # Azure acceleration rally
            (352, -0.055), # Sector rotation pullback
            (462, 0.067),  # Record operating margin beat
        ),
    ),
}


def generate_synthetic_ohlcv(
    spec: SyntheticStockSpec,
    start_date: str = "2024-01-02",
    periods: int = 540,
) -> pd.DataFrame:
    """Generate a realistic daily OHLCV series with regime shifts and market shocks."""
    rng = np.random.default_rng(spec.seed)
    dates = pd.bdate_range(start=start_date, periods=periods)

    dt = 1.0 / 252.0
    daily_mu = (spec.annual_drift - 0.5 * spec.annual_volatility**2) * dt
    daily_sigma = spec.annual_volatility * np.sqrt(dt)

    # Shared macro factor + ticker-specific noise so GOOGL & MSFT exhibit realistic correlation
    macro_rng = np.random.default_rng(999)
    macro_noise = macro_rng.normal(0.0, 1.0, size=periods)
    idio_noise = rng.normal(0.0, 1.0, size=periods)
    combined_z = 0.55 * macro_noise + np.sqrt(1 - 0.55**2) * idio_noise

    returns = daily_mu + daily_sigma * combined_z
    # Add gentle cyclical regimes
    cycle = 0.0005 * np.sin(np.linspace(0, 5.5 * np.pi, periods))
    returns = returns + cycle

    shock_map = dict(spec.shocks)
    for idx, shock_ret in shock_map.items():
        if 0 <= idx < periods:
            returns[idx] = shock_ret

    closes = np.empty(periods, dtype=float)
    closes[0] = spec.start_price
    for i in range(1, periods):
        closes[i] = closes[i - 1] * np.exp(returns[i])

    opens = np.empty(periods, dtype=float)
    opens[0] = spec.start_price * (1.0 + rng.normal(0.0, 0.003))
    for i in range(1, periods):
        opens[i] = closes[i - 1] * (1.0 + rng.normal(0.0, 0.003))

    spread = np.abs(rng.normal(0.009, 0.004, size=periods))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)

    vol_noise = rng.lognormal(mean=0.0, sigma=0.22, size=periods)
    volumes = (spec.base_volume * vol_noise).astype(int)
    for idx in shock_map:
        if 0 <= idx < periods:
            volumes[idx] = int(volumes[idx] * 2.3)

    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": volumes,
        }
    )


def validate_ohlcv_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Validate and normalize an OHLCV DataFrame sorted chronologically."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing required columns: {missing}")

    cleaned = df.copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"])
    for col in ("Open", "High", "Low", "Close", "Volume"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=list(REQUIRED_COLUMNS))
    cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    if len(cleaned) < 60:
        raise ValueError(f"{ticker}: at least 60 trading rows required, got {len(cleaned)}")
    return cleaned


def ensure_sample_datasets(data_dir: Path, tickers: list[str] | None = None) -> dict[str, Path]:
    """Create deterministic CSV datasets in data_dir if they do not yet exist."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target_tickers = tickers or list(DEFAULT_SPECS.keys())
    paths: dict[str, Path] = {}
    for ticker in target_tickers:
        upper = ticker.upper()
        csv_path = data_dir / f"{upper}.csv"
        if not csv_path.exists():
            if upper not in DEFAULT_SPECS:
                raise ValueError(f"No default synthetic spec for ticker '{upper}'. Provide {csv_path}.")
            df = generate_synthetic_ohlcv(DEFAULT_SPECS[upper])
            df.to_csv(csv_path, index=False)
        paths[upper] = csv_path
    return paths


def fetch_yahoo_ohlcv(ticker: str, range_str: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Fetch live daily OHLCV bars from Yahoo Finance public chart API."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker.upper()}"
        f"?range={range_str}&interval={interval}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to fetch live data for {ticker}: {exc}") from exc

    result = payload.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"Unexpected Yahoo Finance response for {ticker}")

    series = result[0]
    timestamps = series["timestamp"]
    quote = series["indicators"]["quote"][0]

    dates = [datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") for ts in timestamps]
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        }
    )
    return validate_ohlcv_dataframe(df, ticker)


def load_stock_data(
    ticker: str,
    data_dir: Path,
    live: bool = False,
) -> pd.DataFrame:
    """Load stock OHLCV data from live Yahoo Finance or local CSV datasets."""
    upper = ticker.upper()
    if live:
        df = fetch_yahoo_ohlcv(upper)
        data_dir.mkdir(parents=True, exist_ok=True)
        df.assign(Date=df["Date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{upper}.csv", index=False)
        return df

    ensure_sample_datasets(data_dir, [upper])
    csv_path = data_dir / f"{upper}.csv"
    raw = pd.read_csv(csv_path)
    return validate_ohlcv_dataframe(raw, upper)
