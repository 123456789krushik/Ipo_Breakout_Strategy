"""Portfolio backtester and performance reporting for the IPO Day-1 Breakout strategy."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from ipo_strategy.config import StrategyConfig
from ipo_strategy.data_fetcher import FetchedStockData, fetch_ipo_data
from ipo_strategy.strategy import (
    PositionState,
    StrategyContext,
    TradeSummary,
    add_indicators,
    evaluate_bar,
    round_to_tick,
)

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class BacktestReport:
    total_tickers: int
    trades_taken: int
    open_mtm_count: int
    skipped_or_untriggered: int
    wins: int
    losses: int
    win_rate_pct: float
    avg_r_multiple: float
    expectancy_r: float
    profit_factor: float
    gross_pnl_inr: float
    net_pnl_inr: float
    max_drawdown_inr: float
    max_drawdown_pct: float = 0.0
    peak_concurrent_positions: int = 0
    peak_deployed_capital_inr: float = 0.0
    total_capital_deployed_inr: float = 0.0
    roi_on_peak_capital_pct: float = 0.0
    avg_holding_days: float = 0.0
    best_trade_inr: float = 0.0
    worst_trade_inr: float = 0.0
    trades: list[TradeSummary] = None  # type: ignore[assignment]
    skipped: list[dict[str, str]] = None  # type: ignore[assignment]
    report_csv: Optional[str] = None
    report_json: Optional[str] = None


def backtest_single_stock(
    data: FetchedStockData,
    cfg: StrategyConfig,
    lot_size: int = 1,
) -> tuple[Optional[TradeSummary], str]:
    """Run deterministic bar-by-bar backtest on a single fetched IPO dataset."""
    df = add_indicators(data.daily_df, cfg)
    ctx = StrategyContext(
        symbol=data.input_symbol,
        resolved_symbol=data.resolved_symbol,
        exchange=data.exchange,
        listing_date=data.listing_date,
        d1_high=data.d1_high,
        d1_low=data.d1_low,
        d1_volume=data.d1_volume,
    )

    if len(df) < 2:
        return None, "Insufficient post-listing candles"

    exit_date = ""
    exit_price = 0.0
    exit_reason = ""

    # Use 1-hour bars from Day 2 onward when entry_confirmation == "1h_close" and hourly_df is available
    use_hourly = (
        cfg.entry_confirmation == "1h_close"
        and data.hourly_df is not None
        and not data.hourly_df.empty
    )
    if use_hourly:
        d1_date = df.index[0].date()
        post_hourly = data.hourly_df[data.hourly_df.index.date > d1_date]
        if not post_hourly.empty:
            daily_by_date = {dt.date(): (idx + 1, df.iloc[idx]) for idx, dt in enumerate(df.index)}
            dates_list = list(post_hourly.index.date)
            for h_idx in range(len(post_hourly)):
                h_ts = post_hourly.index[h_idx]
                h_date = h_ts.date()
                is_day_start = h_idx == 0 or dates_list[h_idx - 1] != h_date
                is_day_end = h_idx == len(post_hourly) - 1 or dates_list[h_idx + 1] != h_date
                day_num, daily_row = daily_by_date.get(h_date, (len(df), df.iloc[-1]))
                merged_bar = daily_row.copy()
                h_row = post_hourly.iloc[h_idx]
                merged_bar["Open"] = float(h_row["Open"])
                merged_bar["High"] = float(h_row["High"])
                merged_bar["Low"] = float(h_row["Low"])
                merged_bar["Close"] = float(h_row["Close"])
                merged_bar["Volume"] = int(h_row["Volume"])

                actions = evaluate_bar(
                    ctx=ctx,
                    bar_date=str(h_date),
                    bar=merged_bar,
                    days_since_listing=day_num,
                    cfg=cfg,
                    lot_size=lot_size,
                    is_intraday_tick=True,
                    use_bar_high_trigger=False,
                    is_day_start=is_day_start,
                    is_day_end=is_day_end,
                    can_enter=True,
                )
                if ctx.state == PositionState.CLOSED:
                    last_act = actions[-1]
                    exit_date = str(h_date)
                    exit_price = last_act.price
                    exit_reason = last_act.event_type
                    break
                if ctx.state == PositionState.SKIPPED:
                    reason = actions[-1].details if actions else "Skipped by filter"
                    return None, reason
        else:
            use_hourly = False

    if not use_hourly:
        for day_idx in range(1, len(df)):
            dt = df.index[day_idx]
            bar = df.iloc[day_idx]
            days_since_listing = day_idx + 1
            actions = evaluate_bar(
                ctx=ctx,
                bar_date=str(dt.date()),
                bar=bar,
                days_since_listing=days_since_listing,
                cfg=cfg,
                lot_size=lot_size,
                is_intraday_tick=False,
            )
            if ctx.state == PositionState.CLOSED:
                last_act = actions[-1]
                exit_date = str(dt.date())
                exit_price = last_act.price
                exit_reason = last_act.event_type
                break
            if ctx.state == PositionState.SKIPPED:
                reason = actions[-1].details if actions else "Skipped by filter"
                return None, reason

    if ctx.qty_total == 0:
        return None, "Never crossed Day-1 High within listing window"

    # Mark open positions to latest close at end of series
    if ctx.state in (PositionState.IN_POSITION, PositionState.TRAILING_2R):
        last_dt = df.index[-1]
        last_close = round_to_tick(float(df.iloc[-1]["Close"]), cfg.tick_size_inr)
        ctx.realized_pnl += (last_close - ctx.entry_price) * ctx.qty_rem
        exit_date = str(last_dt.date())
        exit_price = last_close
        exit_reason = "STILL_OPEN_MTM"

    gross_pnl = round(ctx.realized_pnl, 2)
    avg_notional = ((ctx.entry_price + exit_price) / 2.0) * ctx.qty_total
    costs = round(avg_notional * cfg.roundtrip_cost_pct, 2)
    net_pnl = round(gross_pnl - costs, 2)
    total_risk = ctx.risk_per_share * ctx.qty_total
    r_mult = round(net_pnl / total_risk, 2) if total_risk > 0 else 0.0

    summary = TradeSummary(
        symbol=ctx.symbol,
        resolved_symbol=ctx.resolved_symbol,
        exchange=ctx.exchange,
        listing_date=ctx.listing_date,
        d1_high=round(ctx.d1_high, 2),
        d1_low=round(ctx.d1_low, 2),
        entry_date=ctx.entry_date or "",
        entry_price=round(ctx.entry_price, 2),
        initial_sl=round(ctx.initial_sl, 2),
        final_sl=round(ctx.stop_loss, 2),
        target_2r=round(ctx.target_2r, 2),
        qty_total=ctx.qty_total,
        exit_date=exit_date,
        exit_price=round(exit_price, 2),
        r_multiple=r_mult,
        gross_pnl_inr=gross_pnl,
        net_pnl_inr=net_pnl,
        exit_reason=exit_reason,
        bars_held=ctx.bars_held,
        consolidation_days=ctx.consolidation_days,
    )
    return summary, "OK"


def build_report(
    total_tickers: int,
    trades: list[TradeSummary],
    skipped: list[dict[str, str]],
) -> BacktestReport:
    """Compute portfolio statistics from individual trade summaries."""
    wins = [t for t in trades if t.net_pnl_inr > 0]
    losses = [t for t in trades if t.net_pnl_inr <= 0]
    open_mtm = sum(1 for t in trades if t.exit_reason == "STILL_OPEN_MTM")

    n_trades = len(trades)
    win_rate = round((len(wins) / n_trades) * 100.0, 2) if n_trades else 0.0
    avg_r = round(sum(t.r_multiple for t in trades) / n_trades, 2) if n_trades else 0.0

    gross_wins = sum(t.net_pnl_inr for t in wins)
    gross_losses = abs(sum(t.net_pnl_inr for t in losses))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else (99.99 if gross_wins > 0 else 0.0)

    # Max drawdown across sequential trades + peak concurrent capital deployed
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    events_timeline: list[tuple[str, int, float]] = []
    for t in sorted(trades, key=lambda x: x.entry_date):
        equity += t.net_pnl_inr
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        cap = t.entry_price * t.qty_total
        events_timeline.append((t.entry_date, 1, cap))
        events_timeline.append((t.exit_date or t.entry_date, -1, -cap))

    # Peak concurrent positions & deployed capital (entries before exits on same date)
    events_timeline.sort(key=lambda x: (x[0], -x[1]))
    curr_pos = 0
    curr_cap = 0.0
    peak_pos = 0
    peak_cap = 0.0
    for _, d_pos, d_cap in events_timeline:
        curr_pos += d_pos
        curr_cap += d_cap
        peak_pos = max(peak_pos, curr_pos)
        peak_cap = max(peak_cap, curr_cap)

    total_cap_deployed = round(sum(t.entry_price * t.qty_total for t in trades), 2)
    net_total = round(sum(t.net_pnl_inr for t in trades), 2)
    max_dd_pct = round((max_dd / peak_cap) * 100.0, 2) if peak_cap > 0 else 0.0
    roi_peak_pct = round((net_total / peak_cap) * 100.0, 2) if peak_cap > 0 else 0.0
    avg_hold = round(sum(t.bars_held for t in trades) / n_trades, 1) if n_trades else 0.0
    best_inr = round(max((t.net_pnl_inr for t in trades), default=0.0), 2)
    worst_inr = round(min((t.net_pnl_inr for t in trades), default=0.0), 2)

    return BacktestReport(
        total_tickers=total_tickers,
        trades_taken=n_trades,
        open_mtm_count=open_mtm,
        skipped_or_untriggered=len(skipped),
        wins=len(wins),
        losses=len(losses),
        win_rate_pct=win_rate,
        avg_r_multiple=avg_r,
        expectancy_r=avg_r,
        profit_factor=profit_factor,
        gross_pnl_inr=round(sum(t.gross_pnl_inr for t in trades), 2),
        net_pnl_inr=net_total,
        max_drawdown_inr=round(max_dd, 2),
        max_drawdown_pct=max_dd_pct,
        peak_concurrent_positions=peak_pos,
        peak_deployed_capital_inr=round(peak_cap, 2),
        total_capital_deployed_inr=total_cap_deployed,
        roi_on_peak_capital_pct=roi_peak_pct,
        avg_holding_days=avg_hold,
        best_trade_inr=best_inr,
        worst_trade_inr=worst_inr,
        trades=trades,
        skipped=skipped,
    )


def save_backtest_report(report: BacktestReport, reports_dir: str) -> tuple[str, str]:
    """Persist backtest trade list and summary metrics as CSV and JSON."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")

    csv_path = out_dir / f"backtest_{stamp}.csv"
    json_path = out_dir / f"backtest_{stamp}.json"

    trades_df = pd.DataFrame([asdict(t) for t in report.trades])
    trades_df.to_csv(csv_path, index=False)

    payload = asdict(report)
    payload["report_csv"] = str(csv_path)
    payload["report_json"] = str(json_path)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return str(csv_path), str(json_path)


def run_backtest(
    entries: list[dict],
    cfg: StrategyConfig,
    period: str = "1y",
    save_report: bool = True,
) -> BacktestReport:
    """Fetch yfinance data for all entries and run full NSE/BSE IPO strategy backtest."""
    trades: list[TradeSummary] = []
    skipped: list[dict[str, str]] = []

    for item in entries:
        symbol = item["symbol"]
        lot_size = int(item.get("lot_size", 1))
        listing_override = item.get("listing_date")
        try:
            data = fetch_ipo_data(
                symbol=symbol,
                period=period,
                listing_date_override=listing_override,
                include_intraday=False,
                include_hourly=(cfg.entry_confirmation == "1h_close"),
            )
            trade, reason = backtest_single_stock(data=data, cfg=cfg, lot_size=lot_size)
            if trade:
                trades.append(trade)
            else:
                skipped.append({"symbol": data.resolved_symbol, "reason": reason})
        except Exception as exc:
            skipped.append({"symbol": symbol, "reason": f"Data error: {exc}"})

    report = build_report(total_tickers=len(entries), trades=trades, skipped=skipped)
    if save_report:
        csv_path, json_path = save_backtest_report(report, cfg.reports_dir)
        report.report_csv = csv_path
        report.report_json = json_path
    return report
