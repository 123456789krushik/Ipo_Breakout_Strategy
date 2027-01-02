"""Core IPO Day-1 Breakout strategy engine with Risk Sizing & Open 1:2+ Trailing."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Optional

import pandas as pd

from ipo_strategy.config import StrategyConfig


class PositionState(str, Enum):
    WATCHING = "WATCHING"
    IN_POSITION = "IN_POSITION"
    TRAILING_2R = "TRAILING_2R"
    CLOSED = "CLOSED"
    SKIPPED = "SKIPPED"


@dataclass
class SignalAction:
    event_type: str  # BUY, BOOK_2R_PARTIAL, TRAIL_SL_UPDATE, EXIT_SL, EXIT_TRAIL, SKIP
    symbol: str
    price: float
    qty: int
    stop_loss: float
    r_multiple: float = 0.0
    pnl_inr: float = 0.0
    details: str = ""


@dataclass
class TradeSummary:
    symbol: str
    resolved_symbol: str
    exchange: str
    listing_date: str
    d1_high: float
    d1_low: float
    entry_date: str
    entry_price: float
    initial_sl: float
    final_sl: float
    target_2r: float
    qty_total: int
    exit_date: str
    exit_price: float
    r_multiple: float
    gross_pnl_inr: float
    net_pnl_inr: float
    exit_reason: str
    bars_held: int
    consolidation_days: int = 0


@dataclass
class StrategyContext:
    symbol: str
    resolved_symbol: str
    exchange: str
    listing_date: str
    d1_high: float
    d1_low: float
    d1_volume: int
    state: PositionState = PositionState.WATCHING
    entry_date: Optional[str] = None
    entry_price: float = 0.0
    initial_sl: float = 0.0
    stop_loss: float = 0.0
    target_2r: float = 0.0
    risk_per_share: float = 0.0
    qty_total: int = 0
    qty_rem: int = 0
    realized_pnl: float = 0.0
    hit_2r: bool = False
    bars_held: int = 0
    consolidation_days: int = 0
    events: list[SignalAction] = field(default_factory=list)


def round_to_tick(price: float, tick: float = 0.05) -> float:
    """Round price to NSE/BSE equity tick size (0.05 INR)."""
    if tick <= 0:
        return round(price, 2)
    return round(round(price / tick) * tick, 2)


def compute_position_size(
    entry_price: float,
    stop_loss: float,
    risk_per_trade_inr: float,
    max_capital_inr: float,
    lot_size: int = 1,
    sizing_mode: str = "fixed_risk",
) -> int:
    """Compute share quantity by fixed risk or fixed capital allocation, respecting lot multiple."""
    risk_per_share = entry_price - stop_loss
    if entry_price <= 0 or risk_per_share <= 0:
        return 0

    qty_by_cap = math.floor(max_capital_inr / entry_price)
    if sizing_mode == "fixed_capital":
        raw_qty = qty_by_cap
    else:
        qty_by_risk = math.floor(risk_per_trade_inr / risk_per_share)
        raw_qty = min(qty_by_risk, qty_by_cap)

    if raw_qty <= 0 or lot_size <= 0:
        return 0
    return (raw_qty // lot_size) * lot_size


def validate_day1_candle(ctx: StrategyContext, cfg: StrategyConfig) -> Optional[str]:
    """Return skip reason if Day-1 candle violates liquidity or range filters."""
    if ctx.d1_high <= 0 or ctx.d1_low <= 0 or ctx.d1_high <= ctx.d1_low:
        return "Invalid Day-1 OHLC range"
    if ctx.d1_volume < cfg.min_listing_day_volume:
        return f"Low Day-1 volume ({ctx.d1_volume} < {cfg.min_listing_day_volume})"
    sl_range_pct = (ctx.d1_high - ctx.d1_low) / ctx.d1_high
    if sl_range_pct > cfg.max_sl_pct:
        return f"Day-1 range {sl_range_pct:.1%} > max {cfg.max_sl_pct:.1%}"
    return None


def add_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Attach trailing stop indicators (EMA of Low, Previous Low, ATR) to OHLCV DataFrame."""
    out = df.copy()
    out["EMA_LOW"] = out["Low"].ewm(span=cfg.trail_ema_period, adjust=False).mean()
    out["PREV_LOW"] = out["Low"].shift(1).fillna(out["Low"])

    prev_close = out["Close"].shift(1).fillna(out["Close"])
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR"] = tr.rolling(window=cfg.trail_atr_period, min_periods=1).mean()
    out["AVG_VOL"] = out["Volume"].shift(1).rolling(window=10, min_periods=1).mean().fillna(0.0)
    return out


def compute_trail_stop(row: pd.Series, cfg: StrategyConfig) -> float:
    """Compute candidate trailing SL based on configured open-target trailing method."""
    if cfg.trail_method == "prev_low":
        raw = float(row.get("PREV_LOW", row["Low"]))
    elif cfg.trail_method == "atr":
        raw = float(row["Close"]) - cfg.trail_atr_mult * float(row.get("ATR", 0.0))
    else:
        raw = float(row.get("EMA_LOW", row["Low"]))
    return round_to_tick(raw, cfg.tick_size_inr)


def evaluate_bar(
    ctx: StrategyContext,
    bar_date: str,
    bar: pd.Series,
    days_since_listing: int,
    cfg: StrategyConfig,
    lot_size: int = 1,
    is_intraday_tick: bool = False,
    use_bar_high_trigger: bool = True,
    is_day_start: bool = True,
    is_day_end: bool = True,
    can_enter: bool = True,
) -> list[SignalAction]:
    """Advance the strategy state machine by one bar/candle."""
    actions: list[SignalAction] = []
    o = float(bar["Open"])
    h = float(bar["High"])
    l = float(bar["Low"])
    c = float(bar["Close"])
    vol = int(bar.get("Volume", 0))

    if ctx.state in (PositionState.CLOSED, PositionState.SKIPPED):
        return actions

    # === 1. ENTRY EVALUATION ===
    if ctx.state == PositionState.WATCHING:
        skip_reason = validate_day1_candle(ctx, cfg)
        if skip_reason:
            ctx.state = PositionState.SKIPPED
            act = SignalAction("SKIP", ctx.symbol, c, 0, 0.0, details=skip_reason)
            actions.append(act)
            ctx.events.append(act)
            return actions

        if days_since_listing > cfg.max_days_since_listing:
            ctx.state = PositionState.SKIPPED
            act = SignalAction(
                "SKIP",
                ctx.symbol,
                c,
                0,
                0.0,
                details=f"Exceeded {cfg.max_days_since_listing} trading days since listing",
            )
            actions.append(act)
            ctx.events.append(act)
            return actions

        trigger = round_to_tick(ctx.d1_high * (1.0 + cfg.entry_buffer_pct), cfg.tick_size_inr)
        require_close_confirm = cfg.entry_confirmation in ("1h_close", "1d_close")
        if require_close_confirm or not use_bar_high_trigger:
            price_to_check = c
        else:
            price_to_check = h
        eligible_window = days_since_listing >= cfg.min_days_since_listing
        enough_consol = ctx.consolidation_days >= cfg.min_consolidation_days

        if can_enter and eligible_window and enough_consol and price_to_check >= trigger:
            # Optional volume confirmation (only when prior avg volume exists)
            avg_vol = float(bar.get("AVG_VOL", 0.0))
            if cfg.require_volume_confirm and avg_vol > 0 and vol < avg_vol * cfg.volume_mult:
                return actions

            # Gap-up guard if candle opened above trigger
            if o > trigger:
                gap_pct = (o - ctx.d1_high) / ctx.d1_high
                if gap_pct > cfg.max_gap_up_pct:
                    ctx.state = PositionState.SKIPPED
                    act = SignalAction(
                        "SKIP",
                        ctx.symbol,
                        o,
                        0,
                        0.0,
                        details=f"Gap-up {gap_pct:.1%} > max {cfg.max_gap_up_pct:.1%}",
                    )
                    actions.append(act)
                    ctx.events.append(act)
                    return actions

            if require_close_confirm:
                entry_px = round_to_tick(c, cfg.tick_size_inr)
            elif o > trigger:
                entry_px = round_to_tick(o, cfg.tick_size_inr)
            else:
                entry_px = trigger

            sl_px = round_to_tick(ctx.d1_low - cfg.tick_size_inr, cfg.tick_size_inr)
            qty = compute_position_size(
                entry_price=entry_px,
                stop_loss=sl_px,
                risk_per_trade_inr=cfg.risk_per_trade_inr,
                max_capital_inr=cfg.max_capital_per_trade_inr,
                lot_size=lot_size,
                sizing_mode=cfg.sizing_mode,
            )
            if qty <= 0:
                ctx.state = PositionState.SKIPPED
                act = SignalAction(
                    "SKIP",
                    ctx.symbol,
                    entry_px,
                    0,
                    sl_px,
                    details="Computed qty is 0 under risk/capital/lot constraints",
                )
                actions.append(act)
                ctx.events.append(act)
                return actions

            risk_per_share = entry_px - sl_px
            target_2r = round_to_tick(entry_px + cfg.min_rr_ratio * risk_per_share, cfg.tick_size_inr)

            ctx.entry_date = bar_date
            ctx.entry_price = entry_px
            ctx.initial_sl = sl_px
            ctx.stop_loss = sl_px
            ctx.risk_per_share = risk_per_share
            ctx.target_2r = target_2r
            ctx.qty_total = qty
            ctx.qty_rem = qty
            ctx.bars_held = 1
            ctx.state = PositionState.IN_POSITION

            consol_tag = f" after {ctx.consolidation_days}d consol" if ctx.consolidation_days > 0 else ""
            confirm_tag = f" [{cfg.entry_confirmation}]" if cfg.entry_confirmation != "instant_cross" else ""
            buy_act = SignalAction(
                "BUY",
                ctx.symbol,
                entry_px,
                qty,
                sl_px,
                r_multiple=0.0,
                details=f"Closed > D1 High ({ctx.d1_high:.2f}){consol_tag}{confirm_tag}; SL={sl_px:.2f}; Min 1:2={target_2r:.2f}"
                if require_close_confirm
                else f"Crossed D1 High ({ctx.d1_high:.2f}){consol_tag}; SL={sl_px:.2f}; Min 1:2={target_2r:.2f}",
            )
            actions.append(buy_act)
            ctx.events.append(buy_act)

            # Conservative same-bar SL check on daily bars (not needed on close-confirmed bars except gap)
            if not is_intraday_tick and not require_close_confirm and l <= sl_px:
                gross = (sl_px - entry_px) * qty
                ctx.realized_pnl += gross
                ctx.qty_rem = 0
                ctx.state = PositionState.CLOSED
                sl_act = SignalAction(
                    "EXIT_SL",
                    ctx.symbol,
                    sl_px,
                    qty,
                    sl_px,
                    r_multiple=-1.0,
                    pnl_inr=gross,
                    details="Same-bar conservative SL hit",
                )
                actions.append(sl_act)
                ctx.events.append(sl_act)

        elif is_day_end:
            # Count completed working days consolidating inside/near Day-1 listing candle range
            lower_bound = ctx.d1_low * (1.0 - cfg.consol_low_tolerance_pct)
            if lower_bound <= c <= ctx.d1_high:
                ctx.consolidation_days += 1

        return actions

    # === 2. OPEN POSITION & MINIMUM 1:2 + OPEN TRAILING MANAGEMENT ===
    if is_day_end:
        ctx.bars_held += 1

    # Update causal yesterday's-low stop at bar/day open before checking today's low
    if is_day_start and ctx.state == PositionState.TRAILING_2R and cfg.trail_method == "prev_low":
        prev_low_sl = round_to_tick(float(bar.get("PREV_LOW", l)), cfg.tick_size_inr)
        if prev_low_sl < o:
            ctx.stop_loss = max(ctx.stop_loss, prev_low_sl)

    # Conservative order: check stop-loss first
    if l <= ctx.stop_loss:
        exit_px = min(o, ctx.stop_loss) if o < ctx.stop_loss else ctx.stop_loss
        exit_px = round_to_tick(exit_px, cfg.tick_size_inr)
        gross_rem = (exit_px - ctx.entry_price) * ctx.qty_rem
        ctx.realized_pnl += gross_rem
        closed_qty = ctx.qty_rem
        ctx.qty_rem = 0
        ctx.state = PositionState.CLOSED

        total_r = ctx.realized_pnl / (ctx.risk_per_share * ctx.qty_total)
        ev_type = "EXIT_TRAIL" if ctx.hit_2r else "EXIT_SL"
        act = SignalAction(
            ev_type,
            ctx.symbol,
            exit_px,
            closed_qty,
            ctx.stop_loss,
            r_multiple=round(total_r, 2),
            pnl_inr=round(ctx.realized_pnl, 2),
            details="Trailing stop hit after 1:2+" if ctx.hit_2r else "Initial Day-1 Low SL hit",
        )
        actions.append(act)
        ctx.events.append(act)
        return actions

    # Stage 1 -> Stage 2 transition when minimum 1:2 target is reached
    if not ctx.hit_2r and h >= ctx.target_2r:
        ctx.hit_2r = True
        if cfg.exit_mode_at_2r == "recover_capital":
            # Sell enough shares at 1:2 to withdraw 100% of original invested capital; leave only profit running
            invested_capital = ctx.entry_price * ctx.qty_total
            book_qty = min(ctx.qty_rem, math.ceil(invested_capital / ctx.target_2r))
            if lot_size > 1:
                book_qty = min(ctx.qty_rem, math.ceil(book_qty / lot_size) * lot_size)
        else:
            book_qty = int(math.floor(ctx.qty_total * cfg.partial_exit_at_2r))
            if lot_size > 1:
                book_qty = (book_qty // lot_size) * lot_size

        if book_qty > 0 and book_qty <= ctx.qty_rem:
            partial_pnl = (ctx.target_2r - ctx.entry_price) * book_qty
            ctx.realized_pnl += partial_pnl
            ctx.qty_rem -= book_qty
            ev_name = "EXIT_2R_FULL" if ctx.qty_rem == 0 else "BOOK_2R_PARTIAL"
            if cfg.exit_mode_at_2r == "recover_capital":
                recovered_amt = book_qty * ctx.target_2r
                msg = (
                    f"Recovered ₹{recovered_amt:,.0f} capital ({book_qty}/{ctx.qty_total} sh @ 1:{cfg.min_rr_ratio:.0f}); "
                    + ("position closed" if ctx.qty_rem == 0 else f"{ctx.qty_rem} profit sh running free")
                )
            else:
                msg = (
                    f"Booked {book_qty}/{ctx.qty_total} at 1:{cfg.min_rr_ratio:.0f}; "
                    + ("position closed" if ctx.qty_rem == 0 else "trailing remainder open")
                )
            book_act = SignalAction(
                ev_name,
                ctx.symbol,
                ctx.target_2r,
                book_qty,
                ctx.stop_loss,
                r_multiple=cfg.min_rr_ratio,
                pnl_inr=round(partial_pnl, 2),
                details=msg,
            )
            actions.append(book_act)
            ctx.events.append(book_act)

        if ctx.qty_rem == 0:
            ctx.state = PositionState.CLOSED
            return actions

        # Lock profit floor once 1:2 is reached
        if cfg.exit_mode_at_2r == "recover_capital":
            # Invested capital already withdrawn; protect remaining profit shares at entry (breakeven) + trail
            floor_mult = 0.0
        elif book_qty > 0:
            floor_mult = 1.0
        else:
            floor_mult = cfg.min_rr_ratio if c >= ctx.target_2r + cfg.tick_size_inr else 1.5
        floor_sl = round_to_tick(ctx.entry_price + floor_mult * ctx.risk_per_share, cfg.tick_size_inr)
        ctx.stop_loss = max(ctx.stop_loss, floor_sl)
        ctx.state = PositionState.TRAILING_2R

    # Ratchet trailing stop upward only while in TRAILING_2R (on daily close)
    if is_day_end and ctx.state == PositionState.TRAILING_2R:
        cand_sl = compute_trail_stop(bar, cfg)
        # Never trail above current close (avoids invalid stop placement)
        safe_cand = min(cand_sl, round_to_tick(c - cfg.tick_size_inr, cfg.tick_size_inr))
        if safe_cand > ctx.stop_loss:
            ctx.stop_loss = safe_cand
            trail_act = SignalAction(
                "TRAIL_SL_UPDATE",
                ctx.symbol,
                c,
                ctx.qty_rem,
                ctx.stop_loss,
                r_multiple=round((c - ctx.entry_price) / ctx.risk_per_share, 2),
                details=f"Ratcheted SL up to {ctx.stop_loss:.2f} ({cfg.trail_method})",
            )
            actions.append(trail_act)
            ctx.events.append(trail_act)

    return actions
