"""Configuration settings for the NSE/BSE IPO Day-1 Breakout strategy."""

from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StrategyConfig(BaseSettings):
    """Tunable parameters for NSE & BSE IPO Day-1 Breakout execution and backtesting."""

    # Risk & Position Sizing (INR)
    sizing_mode: Literal["fixed_risk", "fixed_capital"] = Field(
        default="fixed_risk",
        description="'fixed_risk' sizes by risk_per_trade_inr; 'fixed_capital' allocates max_capital_per_trade_inr per trade",
    )
    risk_per_trade_inr: float = Field(default=2000.0, gt=0, description="Max INR risked per trade")
    max_capital_per_trade_inr: float = Field(default=50000.0, gt=0, description="Capital cap per stock")
    max_concurrent_positions: int = Field(default=5, ge=1, description="Max simultaneous open trades")
    tick_size_inr: float = Field(default=0.05, gt=0, description="NSE/BSE equity tick size")
    roundtrip_cost_pct: float = Field(
        default=0.0022,
        ge=0.0,
        description="Estimated Indian CNC delivery STT (0.1% each side) + stamp/exchange/GST (~0.22% round-trip)",
    )

    # IPO Selection & Pro Filters
    entry_confirmation: Literal["1h_close", "instant_cross", "1d_close"] = Field(
        default="1h_close",
        description="Breakout confirmation: '1h_close' waits for 1-hour candle close > D1_High; 'instant_cross' buys intrabar touch; '1d_close' waits for daily close",
    )
    min_days_since_listing: int = Field(
        default=2,
        ge=2,
        description="Minimum trading days since listing before entry (set to 7 for 7+ day IPOs only)",
    )
    max_days_since_listing: int = Field(
        default=45,
        ge=2,
        description="Only monitor/enter IPOs within N trading days of listing",
    )
    min_consolidation_days: int = Field(
        default=0,
        ge=0,
        description="Minimum working days consolidating inside Day-1 range before breakout (e.g. 2 or 3)",
    )
    consol_low_tolerance_pct: float = Field(
        default=0.05,
        ge=0.0,
        le=0.25,
        description="Allowed dip tolerance below D1_Low on daily close while counting consolidation days",
    )
    min_listing_day_volume: int = Field(
        default=10000,
        ge=0,
        description="Minimum Day-1 volume to ensure basic liquidity",
    )
    max_sl_pct: float = Field(
        default=0.20,
        gt=0,
        le=0.50,
        description="Skip stock if (D1_High - D1_Low) / D1_High exceeds this fraction",
    )
    max_gap_up_pct: float = Field(
        default=0.04,
        ge=0.0,
        description="Skip entry if open/LTP gaps above D1_High by more than this fraction",
    )
    entry_buffer_pct: float = Field(
        default=0.001,
        ge=0.0,
        description="Breakout buffer above Day-1 High (0.001 = 0.1%)",
    )
    require_volume_confirm: bool = Field(
        default=False,
        description="If True, require breakout bar volume >= avg prior volume * volume_mult",
    )
    volume_mult: float = Field(default=1.0, gt=0)

    # Target Open, Minimum 1:2 Exit & Trailing Rules
    min_rr_ratio: float = Field(default=2.0, ge=1.0, description="Minimum R:R before profit lock (1:2)")
    exit_mode_at_2r: Literal["partial_pct", "recover_capital"] = Field(
        default="partial_pct",
        description="'partial_pct' books partial_exit_at_2r; 'recover_capital' withdraws 100% invested capital and leaves only profit running",
    )
    partial_exit_at_2r: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Fraction booked at 1:2 (0.50 = book 50%, trail remaining 50% open)",
    )
    trail_method: Literal["ema_low", "prev_low", "atr"] = Field(
        default="ema_low",
        description="Open-target trailing method after minimum 1:2 is hit",
    )
    trail_ema_period: int = Field(default=10, ge=2)
    trail_atr_period: int = Field(default=14, ge=2)
    trail_atr_mult: float = Field(default=2.0, gt=0)

    # Persistence & Optional Alerts
    db_path: str = Field(default="ipo_strategy/ipo_state.db")
    reports_dir: str = Field(default="ipo_strategy/reports")
    telegram_bot_token: Optional[str] = Field(default=None)
    telegram_chat_id: Optional[str] = Field(default=None)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
