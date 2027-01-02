"""Live / Paper-Trading Watchlist Scanner using yfinance and SQLite state persistence."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from ipo_strategy.config import StrategyConfig
from ipo_strategy.data_fetcher import FetchedStockData, fetch_ipo_data
from ipo_strategy.state_store import IPOStateStore
from ipo_strategy.strategy import (
    PositionState,
    SignalAction,
    StrategyContext,
    add_indicators,
    evaluate_bar,
    round_to_tick,
)

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class ScanRow:
    symbol: str
    resolved_symbol: str
    exchange: str
    listing_date: str
    days_since_listing: int
    consolidation_days: int
    d1_high: float
    d1_low: float
    ltp: float
    state: str
    entry_price: float
    stop_loss: float
    target_2r: float
    qty_rem: int
    notes: str
    actions: list[SignalAction]


def _send_telegram_alert(cfg: StrategyConfig, actions: list[SignalAction]) -> None:
    """Dispatch signal notifications to Telegram if credentials are configured."""
    if not actions or not cfg.telegram_bot_token or not cfg.telegram_chat_id:
        return

    lines = ["*NSE/BSE IPO Day-1 Breakout Alert*"]
    for a in actions:
        lines.append(
            f"- *{a.event_type}* `{a.symbol}` | Px: `₹{a.price:.2f}` | Qty: `{a.qty}` | "
            f"SL: `₹{a.stop_loss:.2f}` | R: `{a.r_multiple:.2f}`\n  _{a.details}_"
        )
    text = "\n".join(lines)

    url = f"https://api.telegram.org/bot{cfg.telegram_bot_token}/sendMessage"
    try:
        httpx.post(
            url,
            json={"chat_id": cfg.telegram_chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10.0,
        )
    except Exception:
        pass


def _hourly_bar_end_ist(bar_ts: pd.Timestamp) -> pd.Timestamp:
    """Return NSE/BSE 1-hour candle closing timestamp in IST."""
    if bar_ts.hour == 15 and bar_ts.minute == 15:
        return bar_ts + timedelta(minutes=15)
    return bar_ts + timedelta(minutes=60)


def _build_evaluation_bars(
    data: FetchedStockData,
    cfg: StrategyConfig,
    last_bar_ts: str = "",
) -> tuple[list[tuple[str, pd.Series, int, bool, bool, bool, bool]], float, str]:
    """Build chronological (bar_ts, row, days_since_listing, is_intra, is_day_start, is_day_end, is_completed) sequence."""
    daily_ind = add_indicators(data.daily_df, cfg)
    bars: list[tuple[str, pd.Series, int, bool, bool, bool, bool]] = []
    pending_msg = ""

    if len(daily_ind) < 2:
        ltp = float(daily_ind.iloc[-1]["Close"])
        return bars, ltp, pending_msg

    now_ist = pd.Timestamp(datetime.now(IST))

    # 1H-close mode: replay completed 1-hour bars from Day 2 onward
    if cfg.entry_confirmation == "1h_close" and data.hourly_df is not None and not data.hourly_df.empty:
        d1_date = daily_ind.index[0].date()
        post_hourly = data.hourly_df[data.hourly_df.index.date > d1_date]
        if not post_hourly.empty:
            daily_by_date = {dt.date(): (idx + 1, daily_ind.iloc[idx]) for idx, dt in enumerate(daily_ind.index)}
            dates_list = list(post_hourly.index.date)
            for h_idx in range(len(post_hourly)):
                h_ts = post_hourly.index[h_idx]
                h_date = h_ts.date()
                bar_ts = f"H:{h_ts.strftime('%Y-%m-%d %H:%M')}"
                if last_bar_ts and bar_ts <= last_bar_ts:
                    continue

                is_day_start = h_idx == 0 or dates_list[h_idx - 1] != h_date
                is_day_end = (h_idx == len(post_hourly) - 1 or dates_list[h_idx + 1] != h_date)
                bar_end = _hourly_bar_end_ist(h_ts)
                is_completed = bool(now_ist >= bar_end)
                if not is_completed:
                    is_day_end = False

                day_num, daily_row = daily_by_date.get(h_date, (len(daily_ind), daily_ind.iloc[-1]))
                merged = daily_row.copy()
                h_row = post_hourly.iloc[h_idx]
                merged["Open"] = float(h_row["Open"])
                merged["High"] = float(h_row["High"])
                merged["Low"] = float(h_row["Low"])
                merged["Close"] = float(h_row["Close"])
                merged["Volume"] = int(h_row["Volume"])
                bars.append((bar_ts, merged, day_num, True, is_day_start, is_day_end, is_completed))

                if not is_completed:
                    trigger = round_to_tick(data.d1_high * (1.0 + cfg.entry_buffer_pct), cfg.tick_size_inr)
                    if float(h_row["High"]) >= trigger:
                        pending_msg = f"Crossed D1 High — waiting for 1H candle close ({bar_end.strftime('%H:%M')} IST)"

            if data.intraday_df is not None and not data.intraday_df.empty:
                ltp = float(data.intraday_df.iloc[-1]["Close"])
            else:
                ltp = float(post_hourly.iloc[-1]["Close"])
            return bars, ltp, pending_msg

    last_daily_date = daily_ind.index[-1].date()
    today_intra = pd.DataFrame()
    if data.intraday_df is not None and not data.intraday_df.empty:
        today_intra = data.intraday_df[data.intraday_df.index.date == last_daily_date]

    # Replay prior completed daily bars (Day 2 .. yesterday, or through today if no intraday)
    daily_end = len(daily_ind) - 1 if not today_intra.empty else len(daily_ind)
    for idx in range(1, daily_end):
        dt = daily_ind.index[idx]
        bar_ts = f"D:{dt.date()}"
        if last_bar_ts and bar_ts <= last_bar_ts and not last_bar_ts.startswith("I:"):
            continue
        if last_bar_ts.startswith("I:") and str(dt.date()) <= last_bar_ts[2:12]:
            continue
        bars.append((bar_ts, daily_ind.iloc[idx], idx + 1, False, True, True, True))

    # Replay today's 15m intraday bars chronologically (merging daily trailing indicators)
    if not today_intra.empty:
        daily_template = daily_ind.iloc[-1]
        today_days = len(daily_ind)
        for idx, (ts, intra_row) in enumerate(today_intra.iterrows()):
            bar_ts = f"I:{ts.strftime('%Y-%m-%d %H:%M')}"
            if last_bar_ts and bar_ts <= last_bar_ts:
                continue
            merged = daily_template.copy()
            merged["Open"] = float(intra_row["Open"])
            merged["High"] = float(intra_row["High"])
            merged["Low"] = float(intra_row["Low"])
            merged["Close"] = float(intra_row["Close"])
            merged["Volume"] = int(intra_row["Volume"])
            bars.append((bar_ts, merged, today_days, True, idx == 0, False, True))
        ltp = float(today_intra.iloc[-1]["Close"])
    else:
        ltp = float(daily_ind.iloc[-1]["Close"])

    return bars, ltp, pending_msg


def _ctx_from_db(row: dict[str, Any]) -> StrategyContext:
    return StrategyContext(
        symbol=row["symbol"],
        resolved_symbol=row["resolved_symbol"],
        exchange=row["exchange"],
        listing_date=row["listing_date"],
        d1_high=float(row["d1_high"]),
        d1_low=float(row["d1_low"]),
        d1_volume=int(row["d1_volume"]),
        state=PositionState(row["state"]),
        entry_date=row.get("entry_date"),
        entry_price=float(row.get("entry_price", 0.0)),
        initial_sl=float(row.get("stop_loss", 0.0)),
        stop_loss=float(row.get("stop_loss", 0.0)),
        target_2r=float(row.get("target_2r", 0.0)),
        risk_per_share=float(row.get("risk_per_share", 0.0)),
        qty_total=int(row.get("qty_total", 0)),
        qty_rem=int(row.get("qty_rem", 0)),
        realized_pnl=float(row.get("realized_pnl", 0.0)),
        hit_2r=bool(row.get("hit_2r", 0)),
        consolidation_days=int(row.get("consolidation_days", 0)),
    )


def scan_watchlist(
    entries: list[dict[str, Any]],
    cfg: StrategyConfig,
    store: IPOStateStore,
    replay_history: bool = True,
    recheck: bool = False,
    notify: bool = False,
) -> list[ScanRow]:
    """Scan watched NSE/BSE IPOs, replay consolidation/breakout history, and persist state."""
    results: list[ScanRow] = []
    all_actions: list[SignalAction] = []

    for item in entries:
        symbol = item["symbol"].strip().upper()
        lot_size = int(item.get("lot_size", 1))
        listing_override = item.get("listing_date")

        try:
            data = fetch_ipo_data(
                symbol=symbol,
                period="1y",
                listing_date_override=listing_override,
                include_intraday=True,
                intraday_interval="15m",
                include_hourly=(cfg.entry_confirmation == "1h_close"),
            )
        except Exception as exc:
            results.append(
                ScanRow(
                    symbol=symbol,
                    resolved_symbol=symbol,
                    exchange="?",
                    listing_date="-",
                    days_since_listing=0,
                    consolidation_days=0,
                    d1_high=0.0,
                    d1_low=0.0,
                    ltp=0.0,
                    state="DATA_ERROR",
                    entry_price=0.0,
                    stop_loss=0.0,
                    target_2r=0.0,
                    qty_rem=0,
                    notes=str(exc),
                    actions=[],
                )
            )
            continue

        prior_saved = store.get_ipo(symbol)
        # Guard against transient Yahoo Finance truncation dropping earlier listing days
        if prior_saved and data.listing_date > prior_saved["listing_date"]:
            notes = f"Feed truncated (starts {data.listing_date}); keeping saved Day-1 ({prior_saved['listing_date']})"
            results.append(
                ScanRow(
                    symbol=symbol,
                    resolved_symbol=prior_saved["resolved_symbol"],
                    exchange=prior_saved["exchange"],
                    listing_date=prior_saved["listing_date"],
                    days_since_listing=int(prior_saved.get("days_since_listing", 0)),
                    consolidation_days=int(prior_saved.get("consolidation_days", 0)),
                    d1_high=round(float(prior_saved["d1_high"]), 2),
                    d1_low=round(float(prior_saved["d1_low"]), 2),
                    ltp=round(float(data.daily_df.iloc[-1]["Close"]), 2),
                    state=prior_saved["state"],
                    entry_price=round(float(prior_saved.get("entry_price", 0.0)), 2),
                    stop_loss=round(float(prior_saved.get("stop_loss", 0.0)), 2),
                    target_2r=round(float(prior_saved.get("target_2r", 0.0)), 2),
                    qty_rem=int(prior_saved.get("qty_rem", 0)),
                    notes=notes,
                    actions=[],
                )
            )
            continue

        existing = None if recheck else prior_saved
        if existing:
            ctx = _ctx_from_db(existing)
            notes = existing.get("notes", "")
            last_bar_ts = existing.get("last_bar_ts", "") or ""
        else:
            ctx = StrategyContext(
                symbol=symbol,
                resolved_symbol=data.resolved_symbol,
                exchange=data.exchange,
                listing_date=data.listing_date,
                d1_high=data.d1_high,
                d1_low=data.d1_low,
                d1_volume=data.d1_volume,
            )
            notes = ""
            last_bar_ts = ""

        bars, ltp, pending_msg = _build_evaluation_bars(data, cfg, last_bar_ts=last_bar_ts)
        if not existing and not replay_history and len(bars) > 1:
            # Strict live-only mode: skip earlier days' breakouts if already above D1 High
            prior_daily = data.daily_df.iloc[1:-1]
            if not prior_daily.empty and bool((prior_daily["Close"] > data.d1_high).any()):
                ctx.state = PositionState.SKIPPED
                notes = "Already broke out above D1 High prior to scan"
            bars = bars[-1:]

        days_listed = data.trading_days_available
        actions: list[SignalAction] = []

        if days_listed < 2:
            notes = "Listing Day 1 in progress — waiting for Day 2+"
        else:
            use_high = cfg.entry_confirmation == "instant_cross"
            for bar_ts, eval_bar, bar_days, is_intra, is_day_start, is_day_end, is_completed in bars:
                if ctx.state == PositionState.WATCHING and store.count_active_positions() >= cfg.max_concurrent_positions:
                    notes = f"Max concurrent positions ({cfg.max_concurrent_positions}) reached"
                    if is_completed:
                        last_bar_ts = bar_ts
                    break

                bar_actions = evaluate_bar(
                    ctx=ctx,
                    bar_date=bar_ts[2:],
                    bar=eval_bar,
                    days_since_listing=bar_days,
                    cfg=cfg,
                    lot_size=lot_size,
                    is_intraday_tick=is_intra,
                    use_bar_high_trigger=use_high,
                    is_day_start=is_day_start,
                    is_day_end=is_day_end,
                    can_enter=is_completed,
                )
                actions.extend(bar_actions)
                if is_completed:
                    last_bar_ts = bar_ts

            if actions:
                notes = actions[-1].details
            elif ctx.state == PositionState.WATCHING:
                if pending_msg:
                    notes = pending_msg
                else:
                    dist_pct = ((ctx.d1_high - ltp) / ctx.d1_high) * 100.0 if ctx.d1_high else 0.0
                    if ctx.consolidation_days >= 2:
                        notes = f"Consolidating {ctx.consolidation_days}d in D1 range ({dist_pct:.1f}% below D1 High)"
                    elif not notes:
                        notes = f"{dist_pct:.1f}% below D1 High"

        for act in actions:
            store.log_event(
                symbol=act.symbol,
                event_type=act.event_type,
                price=act.price,
                qty=act.qty,
                stop_loss=act.stop_loss,
                r_multiple=act.r_multiple,
                pnl_inr=act.pnl_inr,
                details=act.details,
            )
            if act.event_type in ("BUY", "BOOK_2R_PARTIAL", "EXIT_2R_FULL", "EXIT_SL", "EXIT_TRAIL"):
                all_actions.append(act)

        store.upsert_ipo(
            {
                "symbol": ctx.symbol,
                "resolved_symbol": ctx.resolved_symbol,
                "exchange": ctx.exchange,
                "listing_date": ctx.listing_date,
                "d1_open": data.d1_open,
                "d1_high": ctx.d1_high,
                "d1_low": ctx.d1_low,
                "d1_close": data.d1_close,
                "d1_volume": ctx.d1_volume,
                "state": ctx.state.value,
                "entry_date": ctx.entry_date,
                "entry_price": ctx.entry_price,
                "stop_loss": ctx.stop_loss,
                "target_2r": ctx.target_2r,
                "risk_per_share": ctx.risk_per_share,
                "qty_total": ctx.qty_total,
                "qty_rem": ctx.qty_rem,
                "realized_pnl": ctx.realized_pnl,
                "hit_2r": int(ctx.hit_2r),
                "consolidation_days": ctx.consolidation_days,
                "days_since_listing": days_listed,
                "last_bar_ts": last_bar_ts,
                "last_price": ltp,
                "notes": notes,
            }
        )

        results.append(
            ScanRow(
                symbol=ctx.symbol,
                resolved_symbol=ctx.resolved_symbol,
                exchange=ctx.exchange,
                listing_date=ctx.listing_date,
                days_since_listing=days_listed,
                consolidation_days=ctx.consolidation_days,
                d1_high=round(ctx.d1_high, 2),
                d1_low=round(ctx.d1_low, 2),
                ltp=round(ltp, 2),
                state=ctx.state.value,
                entry_price=round(ctx.entry_price, 2),
                stop_loss=round(ctx.stop_loss, 2),
                target_2r=round(ctx.target_2r, 2),
                qty_rem=ctx.qty_rem,
                notes=notes,
                actions=actions,
            )
        )

    if notify and all_actions:
        _send_telegram_alert(cfg, all_actions)

    return results
