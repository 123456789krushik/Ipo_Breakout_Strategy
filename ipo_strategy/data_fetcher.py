"""Market data fetching from Yahoo Finance for NSE (.NS) and BSE (.BO) equities."""

from dataclasses import dataclass
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class FetchedStockData:
    """Normalized historical OHLCV bundle for an NSE/BSE IPO."""

    input_symbol: str
    resolved_symbol: str
    exchange: str
    daily_df: pd.DataFrame
    intraday_df: Optional[pd.DataFrame]
    listing_date: str
    d1_open: float
    d1_high: float
    d1_low: float
    d1_close: float
    d1_volume: int
    trading_days_available: int


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize yfinance OHLCV columns and convert index to Asia/Kolkata."""
    if df is None or df.empty:
        return pd.DataFrame()

    clean = df.copy()
    if isinstance(clean.columns, pd.MultiIndex):
        clean.columns = clean.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in clean.columns]
    if missing:
        return pd.DataFrame()

    clean = clean[required].dropna(subset=["Open", "High", "Low", "Close"])
    if clean.empty:
        return clean

    if clean.index.tz is None:
        clean.index = clean.index.tz_localize(IST)
    else:
        clean.index = clean.index.tz_convert(IST)

    clean = clean.sort_index()
    clean["Volume"] = clean["Volume"].fillna(0).astype(int)
    return clean


def _extract_exchange(resolved_symbol: str) -> str:
    upper = resolved_symbol.upper()
    if upper.endswith(".NS"):
        return "NSE"
    if upper.endswith(".BO"):
        return "BSE"
    return "UNKNOWN"


def candidate_symbols(symbol: str) -> list[str]:
    """Return ordered NSE-first, BSE-fallback Yahoo Finance tickers."""
    raw = symbol.strip().upper()
    if raw.endswith((".NS", ".BO")):
        return [raw]
    if " " not in raw:
        # Prefer NSE for liquidity; fall back to BSE for BSE-only SME IPOs.
        return [f"{raw}.NS", f"{raw}.BO"]
    return []


def search_indian_tickers(query: str) -> list[str]:
    """Fallback lookup by company name using yfinance Search, NSE first then BSE."""
    try:
        quotes = yf.Search(query.strip(), max_results=8).quotes or []
    except Exception:
        return []
    ns = [q["symbol"] for q in quotes if str(q.get("symbol", "")).upper().endswith(".NS")]
    bo = [q["symbol"] for q in quotes if str(q.get("symbol", "")).upper().endswith(".BO")]
    # Preserve order while deduplicating
    return list(dict.fromkeys(ns + bo))


def _resample_hourly_to_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalized 1h IST bars into daily OHLCV candles."""
    if hourly_df is None or hourly_df.empty:
        return pd.DataFrame()
    grouped = hourly_df.groupby(hourly_df.index.normalize()).agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    grouped = grouped.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    grouped["Volume"] = grouped["Volume"].fillna(0).astype(int)
    return grouped


def _heal_daily_with_hourly(ticker: yf.Ticker, daily_df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing recent daily candles (common on Yahoo 1d for new IPOs mid-session) using 1h bars."""
    if len(daily_df) > 60:
        return daily_df
    try:
        raw_hourly = ticker.history(period="3mo", interval="1h", auto_adjust=False)
        norm_hourly = _normalize_ohlcv(raw_hourly)
        hourly_daily = _resample_hourly_to_daily(norm_hourly)
    except Exception:
        return daily_df

    if hourly_daily.empty:
        return daily_df
    if daily_df.empty:
        return hourly_daily

    existing_dates = set(daily_df.index.normalize())
    missing_rows = hourly_daily[~hourly_daily.index.normalize().isin(existing_dates)]
    if missing_rows.empty:
        return daily_df

    merged = pd.concat([daily_df, missing_rows]).sort_index()
    return merged


def fetch_ipo_data(
    symbol: str,
    period: str = "1y",
    listing_date_override: Optional[str] = None,
    include_intraday: bool = False,
    intraday_interval: str = "15m",
) -> FetchedStockData:
    """Fetch daily (and optional intraday) OHLCV from yfinance for an NSE/BSE ticker or name."""
    last_error: Optional[Exception] = None
    candidates = candidate_symbols(symbol)
    if not candidates:
        candidates = search_indian_tickers(symbol)

    attempted: set[str] = set()
    idx = 0
    tried_search = False
    while idx < len(candidates) or not tried_search:
        if idx >= len(candidates):
            tried_search = True
            if not symbol.strip().upper().endswith((".NS", ".BO")):
                for found in search_indian_tickers(symbol):
                    if found not in attempted:
                        candidates.append(found)
            if idx >= len(candidates):
                break

        candidate = candidates[idx]
        idx += 1
        if candidate in attempted:
            continue
        attempted.add(candidate)

        try:
            ticker = yf.Ticker(candidate)
            raw_daily = ticker.history(period=period, interval="1d", auto_adjust=False)
            daily_df = _normalize_ohlcv(raw_daily)
            daily_df = _heal_daily_with_hourly(ticker, daily_df)
            if daily_df.empty:
                continue

            if listing_date_override:
                cutoff = pd.Timestamp(listing_date_override, tz=IST).normalize()
                daily_df = daily_df[daily_df.index.normalize() >= cutoff]
                if daily_df.empty:
                    continue

            intraday_df: Optional[pd.DataFrame] = None
            if include_intraday:
                try:
                    raw_intra = ticker.history(period="5d", interval=intraday_interval, auto_adjust=False)
                    norm_intra = _normalize_ohlcv(raw_intra)
                    if not norm_intra.empty:
                        intraday_df = norm_intra
                except Exception:
                    intraday_df = None

            d1 = daily_df.iloc[0]
            return FetchedStockData(
                input_symbol=symbol.strip().upper(),
                resolved_symbol=candidate,
                exchange=_extract_exchange(candidate),
                daily_df=daily_df,
                intraday_df=intraday_df,
                listing_date=str(daily_df.index[0].date()),
                d1_open=float(d1["Open"]),
                d1_high=float(d1["High"]),
                d1_low=float(d1["Low"]),
                d1_close=float(d1["Close"]),
                d1_volume=int(d1["Volume"]),
                trading_days_available=len(daily_df),
            )
        except Exception as exc:
            last_error = exc

    detail = f" ({last_error})" if last_error else ""
    raise ValueError(f"Could not fetch NSE/BSE data from yfinance for '{symbol}'{detail}")
