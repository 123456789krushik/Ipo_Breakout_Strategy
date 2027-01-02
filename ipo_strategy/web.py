"""FastAPI web backend for the NSE & BSE IPO Day-1 Breakout Strategy UI."""

from dataclasses import asdict
from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from ipo_strategy.backtester import run_backtest
from ipo_strategy.config import StrategyConfig
from ipo_strategy.data_fetcher import fetch_ipo_data
from ipo_strategy.scanner import scan_watchlist
from ipo_strategy.state_store import IPOStateStore
from ipo_strategy.universe import fetch_mainboard_ipos

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "dashboard.html"
DEFAULT_WATCHLIST_PATH = BASE_DIR / "watchlist.json"
DEFAULT_REMOVED_PATH = BASE_DIR / "watchlist_removed.json"
_SYNC_CACHE: dict[str, Any] = {"ts": None}

app = FastAPI(title="NSE/BSE IPO Day-1 Breakout Studio", version="1.0.0")


class StrategyParamsPayload(BaseModel):
    entry_confirmation: Literal["1h_close", "instant_cross", "1d_close"] = "1h_close"
    sizing_mode: Literal["fixed_risk", "fixed_capital"] = "fixed_risk"
    risk_per_trade_inr: float = Field(default=2000.0, gt=0)
    max_capital_per_trade_inr: float = Field(default=50000.0, gt=0)
    min_days_since_listing: int = Field(default=2, ge=2)
    max_days_since_listing: int = Field(default=45, ge=2)
    min_consolidation_days: int = Field(default=0, ge=0)
    max_sl_pct: float = Field(default=0.20, gt=0, le=0.50)
    max_gap_up_pct: float = Field(default=0.04, ge=0.0)
    exit_mode_at_2r: Literal["partial_pct", "recover_capital"] = "partial_pct"
    partial_exit_at_2r: float = Field(default=0.50, ge=0.0, le=1.0)
    trail_method: Literal["ema_low", "prev_low", "atr"] = "ema_low"


class ScanRequest(StrategyParamsPayload):
    tickers: Optional[list[str]] = None
    recheck: bool = False
    replay_history: bool = True
    notify: bool = False


class BacktestRequest(StrategyParamsPayload):
    tickers: Optional[list[str]] = None
    period: str = "1y"
    save_report: bool = True
    use_mainboard_1y: bool = False
    lookback_days: int = Field(default=365, ge=30, le=730)


class WatchlistItemPayload(BaseModel):
    symbol: str = Field(min_length=1)
    lot_size: int = Field(default=1, ge=1)
    listing_date: Optional[str] = None


class ResetRequest(BaseModel):
    symbol: Optional[str] = None


def _get_watchlist_path() -> Path:
    return DEFAULT_WATCHLIST_PATH


def _get_removed_path() -> Path:
    return _get_watchlist_path().with_name("watchlist_removed.json")


def _read_removed_symbols() -> set[str]:
    p = _get_removed_path()
    if not p.exists():
        return set()
    try:
        return {str(s).strip().upper() for s in json.loads(p.read_text(encoding="utf-8")) if s}
    except Exception:
        return set()


def _write_removed_symbols(symbols: set[str]) -> None:
    p = _get_removed_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(symbols), indent=2) + "\n", encoding="utf-8")


def _read_watchlist_raw() -> list[dict[str, Any]]:
    path = _get_watchlist_path()
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append({"symbol": item.strip().upper(), "lot_size": 1})
        elif isinstance(item, dict) and item.get("symbol"):
            clean = {
                "symbol": str(item["symbol"]).strip().upper(),
                "lot_size": int(item.get("lot_size", 1)),
            }
            if item.get("listing_date"):
                clean["listing_date"] = str(item["listing_date"]).strip()
            out.append(clean)
    return out


def _write_watchlist(entries: list[dict[str, Any]]) -> None:
    path = _get_watchlist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def _sync_default_1m_watchlist(force: bool = False) -> list[dict[str, Any]]:
    """Ensure default watchlist covers all past 1-month (30d) Mainboard IPOs while preserving user edits."""
    items = _read_watchlist_raw()
    now = datetime.now()
    last_ts = _SYNC_CACHE.get("ts")
    if not force and items and last_ts and (now - last_ts) < timedelta(minutes=15):
        return items

    removed = _read_removed_symbols() if not force else set()
    if force:
        _write_removed_symbols(set())

    try:
        recent_1m = fetch_mainboard_ipos(lookback_days=30)
    except Exception:
        return items

    existing_syms = {i["symbol"] for i in items}
    changed = False
    for ipo in recent_1m:
        sym = str(ipo["symbol"]).strip().upper()
        if sym and sym not in existing_syms and sym not in removed:
            items.append(
                {
                    "symbol": sym,
                    "lot_size": int(ipo.get("lot_size", 1)),
                    "listing_date": ipo.get("listing_date"),
                }
            )
            existing_syms.add(sym)
            changed = True

    if changed:
        _write_watchlist(items)
    _SYNC_CACHE["ts"] = now
    return items


def _read_watchlist() -> list[dict[str, Any]]:
    return _sync_default_1m_watchlist(force=False)


def _entries_from_tickers_or_watchlist(tickers: Optional[list[str]]) -> list[dict[str, Any]]:
    if tickers:
        cleaned = [t.strip().upper() for t in tickers if t and t.strip()]
        if cleaned:
            wl_map = {w["symbol"]: w for w in _read_watchlist()}
            return [wl_map.get(sym, {"symbol": sym, "lot_size": 1}) for sym in cleaned]
    entries = _read_watchlist()
    if not entries:
        raise HTTPException(status_code=400, detail="Watchlist is empty. Add at least one NSE/BSE symbol.")
    return entries


def _build_cfg(params: StrategyParamsPayload) -> StrategyConfig:
    return StrategyConfig(
        entry_confirmation=params.entry_confirmation,
        sizing_mode=params.sizing_mode,
        risk_per_trade_inr=params.risk_per_trade_inr,
        max_capital_per_trade_inr=params.max_capital_per_trade_inr,
        min_days_since_listing=params.min_days_since_listing,
        max_days_since_listing=params.max_days_since_listing,
        min_consolidation_days=params.min_consolidation_days,
        max_sl_pct=params.max_sl_pct,
        max_gap_up_pct=params.max_gap_up_pct,
        exit_mode_at_2r=params.exit_mode_at_2r,
        partial_exit_at_2r=params.partial_exit_at_2r,
        trail_method=params.trail_method,
    )


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="Dashboard template missing.")
    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/watchlist")
def get_watchlist() -> dict[str, Any]:
    return {"items": _read_watchlist()}


@app.post("/api/watchlist")
def add_watchlist_item(payload: WatchlistItemPayload) -> dict[str, Any]:
    sym = payload.symbol.strip().upper()
    items = _read_watchlist_raw()
    updated: dict[str, Any] = {"symbol": sym, "lot_size": payload.lot_size}
    if payload.listing_date:
        updated["listing_date"] = payload.listing_date.strip()

    replaced = False
    for idx, item in enumerate(items):
        if item["symbol"] == sym:
            items[idx] = updated
            replaced = True
            break
    if not replaced:
        items.append(updated)

    removed = _read_removed_symbols()
    if sym in removed:
        removed.discard(sym)
        _write_removed_symbols(removed)

    _write_watchlist(items)
    return {"items": items, "added": updated}


@app.post("/api/watchlist/sync-1m")
def sync_1m_watchlist(replace: bool = False) -> dict[str, Any]:
    """Sync watchlist with all Indian Mainboard IPOs from the past 1 month (30 days)."""
    if replace:
        _write_removed_symbols(set())
        recent = fetch_mainboard_ipos(lookback_days=30)
        items = [
            {
                "symbol": str(ipo["symbol"]).strip().upper(),
                "lot_size": int(ipo.get("lot_size", 1)),
                "listing_date": ipo.get("listing_date"),
            }
            for ipo in recent
        ]
        _write_watchlist(items)
        _SYNC_CACHE["ts"] = datetime.now()
        return {"items": items}
    items = _sync_default_1m_watchlist(force=True)
    return {"items": items}


@app.delete("/api/watchlist/{symbol}")
def delete_watchlist_item(symbol: str) -> dict[str, Any]:
    target = symbol.strip().upper()
    items = _read_watchlist_raw()
    filtered = [item for item in items if item["symbol"] != target]
    if len(filtered) == len(items):
        raise HTTPException(status_code=404, detail=f"Symbol '{target}' not found in watchlist.")
    removed = _read_removed_symbols()
    removed.add(target)
    _write_removed_symbols(removed)
    _write_watchlist(filtered)
    return {"items": filtered}


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    cfg = StrategyConfig()
    store = IPOStateStore(cfg.db_path)
    return {
        "ipos": store.list_ipos(),
        "events": store.list_events(limit=30),
        "defaults": StrategyParamsPayload().model_dump(),
    }


@app.post("/api/scan")
def run_scan_api(payload: ScanRequest) -> dict[str, Any]:
    cfg = _build_cfg(payload)
    entries = _entries_from_tickers_or_watchlist(payload.tickers)
    store = IPOStateStore(cfg.db_path)
    rows = scan_watchlist(
        entries=entries,
        cfg=cfg,
        store=store,
        replay_history=payload.replay_history,
        recheck=payload.recheck,
        notify=payload.notify,
    )
    return {
        "rows": [asdict(r) for r in rows],
        "events": store.list_events(limit=30),
    }


@app.post("/api/backtest")
def run_backtest_api(payload: BacktestRequest) -> dict[str, Any]:
    cfg = _build_cfg(payload)
    if payload.use_mainboard_1y:
        entries = fetch_mainboard_ipos(lookback_days=payload.lookback_days)
        period = "2y" if payload.period == "1y" else payload.period
    else:
        entries = _entries_from_tickers_or_watchlist(payload.tickers)
        period = payload.period
    report = run_backtest(
        entries=entries,
        cfg=cfg,
        period=period,
        save_report=payload.save_report,
    )
    data = asdict(report)
    if report.report_csv:
        data["report_csv_name"] = Path(report.report_csv).name
    return data


@app.get("/api/stock/{symbol}")
def get_stock_chart(symbol: str, period: str = "3mo", interval: str = "1d") -> dict[str, Any]:
    cfg = StrategyConfig()
    store = IPOStateStore(cfg.db_path)
    want_hourly = interval.lower() == "1h"
    try:
        fetched = fetch_ipo_data(
            symbol=symbol,
            period=period,
            include_intraday=False,
            include_hourly=want_hourly,
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    source_df = (
        fetched.hourly_df
        if (want_hourly and fetched.hourly_df is not None and not fetched.hourly_df.empty)
        else fetched.daily_df
    )
    used_interval = "1h" if (want_hourly and source_df is fetched.hourly_df) else "1d"
    time_fmt = "%Y-%m-%d %H:%M" if used_interval == "1h" else "%Y-%m-%d"

    candles = [
        {
            "date": dt.strftime(time_fmt),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        }
        for dt, row in source_df.iterrows()
    ]
    db_row = store.get_ipo(fetched.input_symbol) or store.get_ipo(fetched.resolved_symbol.split(".")[0])
    return {
        "symbol": fetched.input_symbol,
        "resolved_symbol": fetched.resolved_symbol,
        "exchange": fetched.exchange,
        "listing_date": fetched.listing_date,
        "interval": used_interval,
        "d1_high": round(fetched.d1_high, 2),
        "d1_low": round(fetched.d1_low, 2),
        "candles": candles,
        "state_record": db_row,
    }


@app.get("/api/reports/{filename}")
def download_report(filename: str) -> FileResponse:
    cfg = StrategyConfig()
    reports_dir = Path(cfg.reports_dir).resolve()
    target = (reports_dir / filename).resolve()
    if target.parent != reports_dir or not target.exists():
        raise HTTPException(status_code=404, detail="Report file not found.")
    return FileResponse(target, filename=target.name)


@app.post("/api/reset")
def reset_state(payload: ResetRequest) -> dict[str, Any]:
    cfg = StrategyConfig()
    store = IPOStateStore(cfg.db_path)
    deleted = store.reset_symbol(payload.symbol)
    return {"deleted": deleted}
