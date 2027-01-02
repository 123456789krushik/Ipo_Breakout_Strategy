"""Unit tests for the NSE/BSE IPO Day-1 Breakout strategy."""

from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from ipo_strategy.backtester import backtest_single_stock
from ipo_strategy.config import StrategyConfig
from ipo_strategy.data_fetcher import FetchedStockData, _heal_daily_with_hourly, _normalize_ohlcv, candidate_symbols
from ipo_strategy.scanner import scan_watchlist
from ipo_strategy.state_store import IPOStateStore
from ipo_strategy.strategy import PositionState, compute_position_size

IST = ZoneInfo("Asia/Kolkata")


def _make_daily_df(rows: list[tuple[str, float, float, float, float, int]]) -> pd.DataFrame:
    dates = [pd.Timestamp(r[0], tz=IST) for r in rows]
    data = {
        "Open": [r[1] for r in rows],
        "High": [r[2] for r in rows],
        "Low": [r[3] for r in rows],
        "Close": [r[4] for r in rows],
        "Volume": [r[5] for r in rows],
    }
    return pd.DataFrame(data, index=dates)


def _fetched(symbol: str, rows: list[tuple[str, float, float, float, float, int]]) -> FetchedStockData:
    df = _make_daily_df(rows)
    d1 = df.iloc[0]
    return FetchedStockData(
        input_symbol=symbol,
        resolved_symbol=f"{symbol}.NS",
        exchange="NSE",
        daily_df=df,
        intraday_df=None,
        listing_date=str(df.index[0].date()),
        d1_open=float(d1["Open"]),
        d1_high=float(d1["High"]),
        d1_low=float(d1["Low"]),
        d1_close=float(d1["Close"]),
        d1_volume=int(d1["Volume"]),
        trading_days_available=len(df),
    )


def test_candidate_symbols_nse_first_bse_fallback():
    assert candidate_symbols("swiggy") == ["SWIGGY.NS", "SWIGGY.BO"]
    assert candidate_symbols("XYZ.BO") == ["XYZ.BO"]
    assert candidate_symbols("ABC.NS") == ["ABC.NS"]


def test_position_sizing_risk_cap_and_lot_size():
    # Risk = 2000, Entry = 110, SL = 100 -> risk/share = 10 -> 200 shares
    qty = compute_position_size(110.0, 100.0, risk_per_trade_inr=2000.0, max_capital_inr=50000.0, lot_size=1)
    assert qty == 200

    # Capital cap: 50000 / 110 = 454; Risk: 2000 / 2 = 1000 -> capped at 454, SME lot 250 -> 250
    qty_sme = compute_position_size(110.0, 108.0, risk_per_trade_inr=2000.0, max_capital_inr=50000.0, lot_size=250)
    assert qty_sme == 250

    # Fixed capital mode: allocates 10000 / 250 = 40 shares regardless of wide SL
    qty_cap = compute_position_size(
        250.0, 210.0, risk_per_trade_inr=1000.0, max_capital_inr=10000.0, lot_size=1, sizing_mode="fixed_capital"
    )
    assert qty_cap == 40


def test_stop_loss_hit_at_day1_low():
    # Day 1: High 100, Low 90. Day 2 crosses 100.10 -> Entry ~100.10, SL 89.95. Day 3 drops to 88 -> SL hit.
    data = _fetched(
        "TESTSL",
        [
            ("2026-11-01", 95.0, 100.0, 90.0, 96.0, 50000),
            ("2026-11-02", 97.0, 101.0, 96.0, 99.0, 40000),
            ("2026-11-03", 98.0, 98.5, 88.0, 89.0, 60000),
        ],
    )
    cfg = StrategyConfig(
        entry_confirmation="instant_cross",
        risk_per_trade_inr=1000.0,
        max_capital_per_trade_inr=100000.0,
        roundtrip_cost_pct=0.0,
    )
    trade, reason = backtest_single_stock(data, cfg)
    assert reason == "OK"
    assert trade is not None
    assert trade.exit_reason == "EXIT_SL"
    assert trade.r_multiple == -1.0
    assert trade.net_pnl_inr < 0


def test_min_2r_partial_and_open_trailing_runner():
    # Day 1: High 100, Low 90 -> trigger 100.10, SL 89.95, R = 10.15, 2R = 120.40
    # Stock rallies past 2R on Day 4 (High 122), then runs up to 150 before trailing SL exits on Day 8.
    data = _fetched(
        "RUNNER",
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 99.0, 102.0, 98.0, 101.5, 60000),
            ("2026-11-03", 102.0, 112.0, 101.0, 110.0, 70000),
            ("2026-11-04", 111.0, 122.0, 110.0, 121.0, 80000),
            ("2026-11-05", 122.0, 138.0, 121.0, 136.0, 90000),
            ("2026-11-06", 136.0, 150.0, 135.0, 148.0, 95000),
            ("2026-11-07", 147.0, 149.0, 140.0, 142.0, 70000),
            ("2026-11-08", 141.0, 142.0, 100.0, 105.0, 85000),
        ],
    )
    cfg = StrategyConfig(
        entry_confirmation="instant_cross",
        risk_per_trade_inr=1015.0,
        max_capital_per_trade_inr=100000.0,
        partial_exit_at_2r=0.50,
        trail_method="prev_low",
        roundtrip_cost_pct=0.0,
    )
    trade, reason = backtest_single_stock(data, cfg)
    assert reason == "OK"
    assert trade is not None
    assert trade.exit_reason == "EXIT_TRAIL"
    # 50% booked at +2.0R, 50% trailed to Day 7's prev_low (~140 -> ~+3.9R), avg > 2.0R!
    assert trade.r_multiple > 2.5
    assert trade.net_pnl_inr > 2500.0


def test_full_open_trailing_without_partial_booking():
    data = _fetched(
        "FULLTRAIL",
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 99.0, 102.0, 98.0, 101.5, 60000),
            ("2026-11-03", 102.0, 125.0, 101.0, 124.0, 70000),  # Hits 2R (120.40) -> floor +1.5R
            ("2026-11-04", 125.0, 145.0, 124.0, 144.0, 80000),
            ("2026-11-05", 142.0, 144.0, 110.0, 112.0, 85000),  # Stops out at prev_low 124
        ],
    )
    cfg = StrategyConfig(
        entry_confirmation="instant_cross",
        risk_per_trade_inr=1015.0,
        max_capital_per_trade_inr=100000.0,
        partial_exit_at_2r=0.0,
        trail_method="prev_low",
        roundtrip_cost_pct=0.0,
    )
    trade, reason = backtest_single_stock(data, cfg)
    assert reason == "OK"
    assert trade is not None
    assert trade.exit_reason == "EXIT_TRAIL"
    assert trade.r_multiple > 2.0


def test_recover_capital_at_2r_leaves_profit_running():
    # Entry ~100.10, SL 89.95 -> 100 shares (₹10,010 invested). 2R = 120.40.
    # At 2R, sells ceil(10010 / 120.40) = 84 shares to recover full invested capital,
    # leaving 16 profit shares riding free up to 150!
    data = _fetched(
        "FREERIDE",
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 99.0, 102.0, 98.0, 101.5, 60000),
            ("2026-11-03", 102.0, 125.0, 101.0, 124.0, 70000),
            ("2026-11-04", 125.0, 152.0, 124.0, 150.0, 80000),
            ("2026-11-05", 148.0, 149.0, 110.0, 112.0, 85000),
        ],
    )
    cfg = StrategyConfig(
        entry_confirmation="instant_cross",
        sizing_mode="fixed_capital",
        max_capital_per_trade_inr=10010.0,
        exit_mode_at_2r="recover_capital",
        trail_method="prev_low",
        roundtrip_cost_pct=0.0,
    )
    trade, reason = backtest_single_stock(data, cfg)
    assert reason == "OK"
    assert trade is not None
    assert trade.qty_total == 100
    assert trade.exit_reason == "EXIT_TRAIL"
    # 84 shares exited at 120.40 (+20.30/sh = +1705.20), 16 profit shares exited at prev_low 124.00 (+23.90/sh = +382.40)
    assert trade.net_pnl_inr == 2087.60
    assert trade.r_multiple > 2.0


def test_gap_up_and_wide_day1_filters():
    # Wide Day-1 (>20% range): High 100, Low 70 (30% range) -> skipped
    wide = _fetched(
        "WIDE",
        [
            ("2026-11-01", 80.0, 100.0, 70.0, 90.0, 50000),
            ("2026-11-02", 95.0, 105.0, 94.0, 103.0, 50000),
        ],
    )
    cfg = StrategyConfig(max_sl_pct=0.20)
    trade, reason = backtest_single_stock(wide, cfg)
    assert trade is None
    assert "Day-1 range" in reason

    # Gap-up > 4% above D1 High (100 -> opens 108) -> skipped
    gap = _fetched(
        "GAPUP",
        [
            ("2026-11-01", 95.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 108.0, 112.0, 106.0, 110.0, 50000),
        ],
    )
    trade2, reason2 = backtest_single_stock(gap, cfg)
    assert trade2 is None
    assert "Gap-up" in reason2


def test_scanner_replays_consolidation_breakout_and_strict_mode(tmp_path):
    db_file = str(tmp_path / "test_state.db")
    store = IPOStateStore(db_file)
    cfg = StrategyConfig(db_path=db_file, min_consolidation_days=2, entry_confirmation="instant_cross")

    # Consolidated 3 days inside D1 range (90-100), then broke out on Day 5 (High 105)
    consol_breakout = _fetched(
        "CONSOLIPO",
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 96.0, 50000),
            ("2026-11-02", 95.0, 99.0, 91.0, 95.0, 40000),
            ("2026-11-03", 95.0, 98.5, 92.0, 97.0, 42000),
            ("2026-11-04", 97.0, 99.5, 94.0, 98.5, 45000),
            ("2026-11-05", 99.0, 105.0, 98.0, 104.0, 80000),
        ],
    )

    with patch("ipo_strategy.scanner.fetch_ipo_data", return_value=consol_breakout):
        rows = scan_watchlist([{"symbol": "CONSOLIPO", "lot_size": 1}], cfg, store, replay_history=True)

    assert len(rows) == 1
    assert rows[0].consolidation_days == 3
    assert rows[0].state == PositionState.IN_POSITION.value
    assert rows[0].entry_price == 100.10
    assert rows[0].stop_loss == 89.95
    assert store.get_ipo("CONSOLIPO")["consolidation_days"] == 3

    # Strict live-only mode (replay_history=False) skips if earlier days already broke out
    db_file2 = str(tmp_path / "test_state2.db")
    store2 = IPOStateStore(db_file2)
    cfg2 = StrategyConfig(db_path=db_file2)
    old_breakout = _fetched(
        "LATEIPO",
        [
            ("2026-11-01", 95.0, 100.0, 90.0, 96.0, 50000),
            ("2026-11-02", 97.0, 106.0, 96.0, 105.0, 60000),
            ("2026-11-03", 105.0, 107.0, 104.0, 106.0, 40000),
        ],
    )
    with patch("ipo_strategy.scanner.fetch_ipo_data", return_value=old_breakout):
        rows2 = scan_watchlist([{"symbol": "LATEIPO", "lot_size": 1}], cfg2, store2, replay_history=False)

    assert rows2[0].state == PositionState.SKIPPED.value
    assert store2.get_ipo("LATEIPO")["state"] == PositionState.SKIPPED.value


def test_min_consolidation_days_blocks_early_day2_breakout():
    data = _fetched(
        "EARLY",
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 99.0, 104.0, 98.0, 103.0, 60000),  # Breaks out Day 2 with 0 consolidation days
        ],
    )
    cfg = StrategyConfig(min_consolidation_days=2)
    trade, reason = backtest_single_stock(data, cfg)
    assert trade is None
    assert "Never crossed" in reason


def test_heal_daily_with_hourly_recovers_missing_day1():
    # Simulate Yahoo 1d returning only Day 2 (2026-12-31), while 1h has Day 1 (2026-12-30) + Day 2
    # Include a 09:15 Volume=0 SPOS pre-open ghost bar at Low=127.0 (issue price) that must be ignored.
    daily_only_day2 = _make_daily_df([("2026-12-31", 144.0, 149.8, 143.0, 148.0, 50000)])
    hourly_idx = pd.to_datetime(
        [
            "2026-12-30 09:15:00+05:30",
            "2026-12-30 10:15:00+05:30",
            "2026-12-30 14:15:00+05:30",
            "2026-12-31 09:15:00+05:30",
        ]
    )
    raw_hourly = pd.DataFrame(
        {
            "Open": [127.0, 150.0, 145.0, 144.0],
            "High": [155.0, 162.0, 148.0, 149.8],
            "Low": [127.0, 141.0, 142.0, 143.0],
            "Close": [150.0, 146.0, 143.4, 148.0],
            "Volume": [0, 30000, 20000, 50000],
        },
        index=hourly_idx,
    )

    class DummyTicker:
        def history(self, period=None, interval=None, auto_adjust=False):
            return raw_hourly

    healed = _heal_daily_with_hourly(DummyTicker(), daily_only_day2)
    assert len(healed) == 2
    assert str(healed.index[0].date()) == "2026-12-30"
    assert float(healed.iloc[0]["High"]) == 162.0
    assert float(healed.iloc[0]["Low"]) == 141.0  # 09:15 Volume=0 ghost low (127.0) excluded
    assert str(healed.index[1].date()) == "2026-12-31"


def test_universe_fy_and_catalog_merge():
    from ipo_strategy.universe import _indian_fy_for_date, _load_seed_catalog

    assert _indian_fy_for_date(pd.Timestamp("2027-01-02")) == "2026-27"
    assert _indian_fy_for_date(pd.Timestamp("2026-12-30")) == "2026-27"
    assert _indian_fy_for_date(pd.Timestamp("2027-04-01")) == "2027-28"
    cat = _load_seed_catalog()
    assert len(cat) >= 130


def test_1h_close_blocks_wick_touch_and_enters_on_confirmed_close():
    # Day 1: High 100, Low 90 -> trigger 100.10.
    # Day 2 1H bar 1: High 102.0 >= 100.10, Close 99.50 < 100.10 -> NO entry!
    # Day 2 1H bar 2: Open 99.60, High 103.0, Close 101.80 >= 100.10 -> BUY at 101.80!
    daily = _make_daily_df(
        [
            ("2026-11-01", 94.0, 100.0, 90.0, 98.0, 50000),
            ("2026-11-02", 99.0, 103.0, 98.0, 101.8, 80000),
        ]
    )
    hourly_idx = pd.to_datetime(
        [
            "2026-11-01 10:15:00+05:30",
            "2026-11-02 09:15:00+05:30",
            "2026-11-02 10:15:00+05:30",
        ]
    )
    hourly = pd.DataFrame(
        {
            "Open": [94.0, 99.0, 99.6],
            "High": [100.0, 102.0, 103.0],
            "Low": [90.0, 98.0, 99.5],
            "Close": [98.0, 99.5, 101.8],
            "Volume": [50000, 30000, 50000],
        },
        index=hourly_idx,
    )
    data = FetchedStockData(
        input_symbol="ONEHOUR",
        resolved_symbol="ONEHOUR.NS",
        exchange="NSE",
        daily_df=daily,
        intraday_df=None,
        hourly_df=hourly,
        listing_date="2026-11-01",
        d1_open=94.0,
        d1_high=100.0,
        d1_low=90.0,
        d1_close=98.0,
        d1_volume=50000,
        trading_days_available=2,
    )
    cfg = StrategyConfig(entry_confirmation="1h_close", roundtrip_cost_pct=0.0)
    trade, reason = backtest_single_stock(data, cfg)
    assert reason == "OK"
    assert trade is not None
    assert trade.entry_price == 101.80
