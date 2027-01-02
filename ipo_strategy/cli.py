"""CLI entrypoint for NSE/BSE IPO Day-1 Breakout backtesting and live scanning."""

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

from ipo_strategy.backtester import BacktestReport, run_backtest
from ipo_strategy.config import StrategyConfig
from ipo_strategy.scanner import ScanRow, scan_watchlist
from ipo_strategy.state_store import IPOStateStore


def _load_entries(watchlist_path: str | None, tickers: list[str] | None) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if tickers:
        for t in tickers:
            entries.append({"symbol": t.strip().upper(), "lot_size": 1})
    elif watchlist_path:
        raw = json.loads(Path(watchlist_path).read_text(encoding="utf-8"))
        for item in raw:
            if isinstance(item, str):
                entries.append({"symbol": item.strip().upper(), "lot_size": 1})
            elif isinstance(item, dict) and item.get("symbol"):
                entries.append(item)
    if not entries:
        raise ValueError("Provide either --tickers or a non-empty --watchlist JSON file.")
    return entries


def _print_backtest_report(report: BacktestReport) -> None:
    print("\n" + "=" * 104)
    print("NSE/BSE IPO DAY-1 BREAKOUT — BACKTEST REPORT")
    print("=" * 104)
    print(
        f"Tickers: {report.total_tickers} | Trades: {report.trades_taken} "
        f"(Open MTM: {report.open_mtm_count}) | Skipped/No Entry: {report.skipped_or_untriggered}"
    )
    print(
        f"Wins: {report.wins} | Losses: {report.losses} | Win Rate: {report.win_rate_pct:.1f}% | "
        f"Avg R: {report.avg_r_multiple:.2f}R | Profit Factor: {report.profit_factor:.2f}"
    )
    print(
        f"Gross P&L: ₹{report.gross_pnl_inr:,.2f} | Net P&L (after CNC costs): ₹{report.net_pnl_inr:,.2f} | "
        f"Max Drawdown: ₹{report.max_drawdown_inr:,.2f} ({report.max_drawdown_pct:.2f}% of peak capital)"
    )
    print(
        f"Peak Concurrent Trades: {report.peak_concurrent_positions} | "
        f"Peak Capital Deployed: ₹{report.peak_deployed_capital_inr:,.2f} | "
        f"ROI on Peak Capital: {report.roi_on_peak_capital_pct:.2f}% | "
        f"Avg Hold: {report.avg_holding_days}d | Best: ₹{report.best_trade_inr:,.2f} | Worst: ₹{report.worst_trade_inr:,.2f}"
    )

    if report.trades:
        print("\n--- Executed Trades ---")
        header = (
            f"{'Symbol':<15} {'Listed':<10} {'Consol':>6} {'D1 High':>8} {'D1 Low':>8} "
            f"{'Entry':>8} {'SL':>8} {'Min2R':>8} {'Exit':>8} {'Qty':>5} {'R':>6} {'Net(₹)':>10} {'Reason'}"
        )
        print(header)
        print("-" * len(header))
        for t in report.trades:
            print(
                f"{t.resolved_symbol:<15} {t.listing_date:<10} {t.consolidation_days:>5d}d "
                f"{t.d1_high:>8.2f} {t.d1_low:>8.2f} {t.entry_price:>8.2f} {t.final_sl:>8.2f} "
                f"{t.target_2r:>8.2f} {t.exit_price:>8.2f} {t.qty_total:>5d} {t.r_multiple:>6.2f} "
                f"{t.net_pnl_inr:>10,.2f} {t.exit_reason}"
            )

    if report.skipped:
        print("\n--- Skipped / Untriggered ---")
        for s in report.skipped:
            print(f"  - {s['symbol']}: {s['reason']}")

    if report.report_csv:
        print(f"\nSaved CSV : {report.report_csv}")
        print(f"Saved JSON: {report.report_json}")
    print("=" * 104 + "\n")


def _print_scan_rows(rows: list[ScanRow]) -> None:
    print("\n" + "=" * 118)
    print("NSE/BSE IPO DAY-1 BREAKOUT — LIVE WATCHLIST SCAN")
    print("=" * 118)
    header = (
        f"{'Symbol':<15} {'Listed':<10} {'Days':>4} {'Consol':>6} {'D1 High':>8} {'D1 Low':>8} "
        f"{'LTP':>8} {'State':<13} {'Entry':>8} {'SL':>8} {'Min2R':>8} {'Qty':>5} {'Notes'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.resolved_symbol:<15} {r.listing_date:<10} {r.days_since_listing:>4d} {r.consolidation_days:>5d}d "
            f"{r.d1_high:>8.2f} {r.d1_low:>8.2f} {r.ltp:>8.2f} {r.state:<13} "
            f"{r.entry_price:>8.2f} {r.stop_loss:>8.2f} {r.target_2r:>8.2f} {r.qty_rem:>5d} {r.notes}"
        )
    print("=" * 118 + "\n")


def _build_config(args: argparse.Namespace) -> StrategyConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "entry_mode", None) is not None:
        overrides["entry_confirmation"] = args.entry_mode
    if getattr(args, "sizing_mode", None) is not None:
        overrides["sizing_mode"] = args.sizing_mode
    if getattr(args, "risk", None) is not None:
        overrides["risk_per_trade_inr"] = args.risk
    if getattr(args, "max_capital", None) is not None:
        overrides["max_capital_per_trade_inr"] = args.max_capital
    if getattr(args, "min_days", None) is not None:
        overrides["min_days_since_listing"] = args.min_days
    if getattr(args, "max_days", None) is not None:
        overrides["max_days_since_listing"] = args.max_days
    if getattr(args, "min_consol_days", None) is not None:
        overrides["min_consolidation_days"] = args.min_consol_days
    if getattr(args, "exit_mode", None) is not None:
        overrides["exit_mode_at_2r"] = args.exit_mode
    if getattr(args, "partial_2r", None) is not None:
        overrides["partial_exit_at_2r"] = args.partial_2r
    if getattr(args, "trail_method", None) is not None:
        overrides["trail_method"] = args.trail_method
    if getattr(args, "db_path", None) is not None:
        overrides["db_path"] = args.db_path
    return StrategyConfig(**overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE/BSE IPO Day-1 Breakout Strategy CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--watchlist", default="ipo_strategy/watchlist.json", help="Path to watchlist JSON")
        p.add_argument("--tickers", nargs="+", help="Override watchlist with explicit symbols or company names")
        p.add_argument(
            "--entry-mode",
            choices=["1h_close", "instant_cross", "1d_close"],
            help="Entry confirmation mode (default: 1h_close)",
        )
        p.add_argument("--sizing-mode", choices=["fixed_risk", "fixed_capital"], help="Position sizing mode")
        p.add_argument("--risk", type=float, help="INR risk per trade (default 2000)")
        p.add_argument("--max-capital", type=float, help="Max INR capital per trade (default 50000)")
        p.add_argument("--min-days", type=int, help="Min trading days since listing (default 2; use 7 for 7+ day IPOs)")
        p.add_argument("--max-days", type=int, help="Max trading days since listing (default 45)")
        p.add_argument("--min-consol-days", type=int, help="Min consolidation days inside D1 range (default 0; e.g. 2 or 3)")
        p.add_argument(
            "--exit-mode",
            choices=["partial_pct", "recover_capital"],
            help="Exit behavior at 1:2: partial_pct or recover_capital (withdraw invested capital, ride profit free)",
        )
        p.add_argument("--partial-2r", type=float, help="Fraction to book at 1:2 (0.0 to 1.0)")
        p.add_argument("--trail-method", choices=["ema_low", "prev_low", "atr"], help="Open trailing method")
        p.add_argument("--db-path", help="Custom SQLite state DB path")

    p_bt = sub.add_parser("backtest", help="Backtest strategy using historical yfinance data")
    add_common_flags(p_bt)
    p_bt.add_argument("--mainboard-1y", action="store_true", help="Auto-fetch all Indian Mainboard IPOs from past 1 year")
    p_bt.add_argument("--period", default="1y", help="yfinance history period (e.g. 3mo, 6mo, 1y, max)")
    p_bt.add_argument("--no-save", action="store_true", help="Do not write CSV/JSON report files")

    p_scan = sub.add_parser("scan", help="Scan live/paper watchlist using yfinance")
    add_common_flags(p_scan)
    p_scan.add_argument("--no-replay", action="store_true", help="Skip replaying past breakout bars for newly added tickers")
    p_scan.add_argument("--recheck", action="store_true", help="Re-evaluate watchlist symbols from Day 1")
    p_scan.add_argument("--notify", action="store_true", help="Send Telegram alerts if configured")
    p_scan.add_argument("--watch", type=int, default=0, help="Repeat scan every N seconds (0 = single run)")

    p_status = sub.add_parser("status", help="Show persisted positions and recent trade events")
    p_status.add_argument("--db-path", default="ipo_strategy/ipo_state.db")

    p_reset = sub.add_parser("reset", help="Clear persisted SQLite state")
    p_reset.add_argument("--symbol", help="Only clear a single ticker")
    p_reset.add_argument("--db-path", default="ipo_strategy/ipo_state.db")

    p_serve = sub.add_parser("serve", help="Launch interactive web frontend dashboard")
    p_serve.add_argument(
        "--host",
        default="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1",
        help="Bind host (default 127.0.0.1 locally, 0.0.0.0 when PORT env is set)",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8050")),
        help="Bind port (default PORT env or 8050)",
    )

    args = parser.parse_args()
    cfg = _build_config(args)

    if args.command == "backtest":
        if args.mainboard_1y:
            from ipo_strategy.universe import fetch_mainboard_ipos

            entries = fetch_mainboard_ipos(lookback_days=365)
            print(f"Loaded {len(entries)} Indian Mainboard IPOs listed in past 1 year.")
        else:
            entries = _load_entries(args.watchlist, args.tickers)
        report = run_backtest(entries=entries, cfg=cfg, period=args.period, save_report=not args.no_save)
        _print_backtest_report(report)
    elif args.command == "scan":
        entries = _load_entries(args.watchlist, args.tickers)
        store = IPOStateStore(cfg.db_path)
        while True:
            rows = scan_watchlist(
                entries=entries,
                cfg=cfg,
                store=store,
                replay_history=not args.no_replay,
                recheck=args.recheck,
                notify=args.notify,
            )
            _print_scan_rows(rows)
            if args.watch <= 0:
                break
            time.sleep(args.watch)
    elif args.command == "status":
        store = IPOStateStore(cfg.db_path)
        ipos = store.list_ipos()
        events = store.list_events(limit=20)
        print(f"\nWatched IPOs ({len(ipos)}):")
        for r in ipos:
            print(
                f"  {r['resolved_symbol']:<15} | {r['state']:<13} | Days:{r.get('days_since_listing', 0):>2d} "
                f"| Consol:{r.get('consolidation_days', 0):>2d}d | D1: {r['d1_low']:.2f}-{r['d1_high']:.2f} "
                f"| LTP: {r['last_price']:.2f} | Entry: {r['entry_price']:.2f} | SL: {r['stop_loss']:.2f} "
                f"| Min2R: {r['target_2r']:.2f} | Qty: {r['qty_rem']}"
            )
        print(f"\nRecent Trade Events ({len(events)}):")
        for e in events:
            print(
                f"  [{e['created_at']}] {e['event_type']:<15} {e['symbol']:<12} "
                f"@ ₹{e['price']:.2f} x{e['qty']} | SL: ₹{e['stop_loss']:.2f} | {e['details']}"
            )
    elif args.command == "reset":
        store = IPOStateStore(cfg.db_path)
        deleted = store.reset_symbol(args.symbol)
        print(f"Cleared {deleted} record(s) from {cfg.db_path}.")
    elif args.command == "serve":
        import uvicorn

        print(f"Starting IPO Day-1 Breakout Studio at http://{args.host}:{args.port}")
        uvicorn.run("ipo_strategy.web:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
