"""Market data fetching from Yahoo Finance for NSE (.NS) and BSE (.BO) equities."""

from datetime import datetime, timedelta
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
    hourly_df: Optional[pd.DataFrame] = None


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


def _drop_preopen_zero_vol_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Drop Yahoo 09:15 IST Volume=0 pre-open ghost bars on days that have real traded bars."""
    if df is None or df.empty:
        return pd.DataFrame()
    day_has_vol = df.groupby(df.index.normalize())["Volume"].transform("max") > 0
    filtered = df[(df["Volume"] > 0) | (~day_has_vol)]
    return filtered if not filtered.empty else df


def _resample_hourly_to_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalized 1h IST bars into daily OHLCV candles, dropping zero-volume pre-open bars."""
    if hourly_df is None or hourly_df.empty:
        return pd.DataFrame()

    filtered = _drop_preopen_zero_vol_bars(hourly_df)
    grouped = filtered.groupby(filtered.index.normalize()).agg(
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


def _fetch_hourly_df(ticker: yf.Ticker, period: str = "3mo") -> Optional[pd.DataFrame]:
    """Fetch normalized 1h IST bars (up to 730d limit on Yahoo Finance), filtering pre-open ghost bars."""
    hl_period = "2y" if period in ("2y", "5y", "max") else ("1y" if period == "1y" else "3mo")
    try:
        raw_hourly = ticker.history(period=hl_period, interval="1h", auto_adjust=False)
        norm_hourly = _normalize_ohlcv(raw_hourly)
        if norm_hourly.empty:
            return None
        return _drop_preopen_zero_vol_bars(norm_hourly)
    except Exception:
        return None


def _heal_daily_with_hourly(
    ticker: yf.Ticker,
    daily_df: pd.DataFrame,
    pre_fetched_hourly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Fill missing recent daily candles (common on Yahoo 1d for new IPOs mid-session) using 1h bars."""
    if len(daily_df) > 60 and pre_fetched_hourly is None:
        return daily_df
    try:
        if pre_fetched_hourly is not None:
            hourly_daily = _resample_hourly_to_daily(pre_fetched_hourly)
        else:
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


def _period_to_days(period: str) -> int:
    mapping = {"1mo": 35, "3mo": 95, "6mo": 190, "1y": 370, "2y": 740, "5y": 1850, "max": 3650}
    return mapping.get(period, 370)


def _fetch_daily_df(
    ticker: yf.Ticker,
    period: str,
    pre_fetched_hourly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Fetch 1d OHLCV with explicit start/end fallback if Yahoo's period endpoint truncates."""
    raw_daily = ticker.history(period=period, interval="1d", auto_adjust=False)
    daily_df = _normalize_ohlcv(raw_daily)
    if len(daily_df) <= 1:
        try:
            end_dt = datetime.now(IST).date() + timedelta(days=2)
            start_dt = end_dt - timedelta(days=_period_to_days(period))
            raw_range = ticker.history(
                start=start_dt.isoformat(),
                end=end_dt.isoformat(),
                interval="1d",
                auto_adjust=False,
            )
            range_df = _normalize_ohlcv(raw_range)
            if len(range_df) > len(daily_df):
                daily_df = range_df
        except Exception:
            pass
    return _heal_daily_with_hourly(ticker, daily_df, pre_fetched_hourly=pre_fetched_hourly)


def fetch_ipo_data(
    symbol: str,
    period: str = "1y",
    listing_date_override: Optional[str] = None,
    include_intraday: bool = False,
    intraday_interval: str = "15m",
    include_hourly: bool = False,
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
            hourly_df = _fetch_hourly_df(ticker, period=period) if include_hourly else None
            daily_df = _fetch_daily_df(ticker, period, pre_fetched_hourly=hourly_df)
            if daily_df.empty:
                continue

            if listing_date_override:
                cutoff = pd.Timestamp(listing_date_override, tz=IST).normalize()
                daily_df = daily_df[daily_df.index.normalize() >= cutoff]
                if hourly_df is not None:
                    hourly_df = hourly_df[hourly_df.index.normalize() >= cutoff]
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
                hourly_df=hourly_df,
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
