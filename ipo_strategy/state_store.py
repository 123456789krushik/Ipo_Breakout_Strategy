"""SQLite state persistence for IPO Day-1 levels, open positions, and event logs."""

from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Optional
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def _now_ist_iso() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S %Z")


class IPOStateStore:
    """Thread-safe lightweight SQLite repository for scanner state and trade events."""

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watched_ipos (
                    symbol TEXT PRIMARY KEY,
                    resolved_symbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    listing_date TEXT NOT NULL,
                    d1_open REAL NOT NULL,
                    d1_high REAL NOT NULL,
                    d1_low REAL NOT NULL,
                    d1_close REAL NOT NULL,
                    d1_volume INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    entry_date TEXT,
                    entry_price REAL DEFAULT 0.0,
                    stop_loss REAL DEFAULT 0.0,
                    target_2r REAL DEFAULT 0.0,
                    risk_per_share REAL DEFAULT 0.0,
                    qty_total INTEGER DEFAULT 0,
                    qty_rem INTEGER DEFAULT 0,
                    realized_pnl REAL DEFAULT 0.0,
                    hit_2r INTEGER DEFAULT 0,
                    consolidation_days INTEGER DEFAULT 0,
                    days_since_listing INTEGER DEFAULT 0,
                    last_bar_ts TEXT DEFAULT '',
                    last_price REAL DEFAULT 0.0,
                    last_checked_at TEXT,
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS trade_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    price REAL NOT NULL,
                    qty INTEGER NOT NULL,
                    stop_loss REAL DEFAULT 0.0,
                    r_multiple REAL DEFAULT 0.0,
                    pnl_inr REAL DEFAULT 0.0,
                    details TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing DBs
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(watched_ipos)").fetchall()
            }
            migrations = {
                "consolidation_days": "INTEGER DEFAULT 0",
                "days_since_listing": "INTEGER DEFAULT 0",
                "last_bar_ts": "TEXT DEFAULT ''",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE watched_ipos ADD COLUMN {col_name} {col_def}")

    def get_ipo(self, symbol: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM watched_ipos WHERE symbol = ?", (symbol.upper(),)
            ).fetchone()
            return dict(row) if row else None

    def list_ipos(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM watched_ipos ORDER BY listing_date DESC, symbol ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def count_active_positions(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM watched_ipos WHERE state IN ('IN_POSITION', 'TRAILING_2R')"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_ipo(self, record: dict[str, Any]) -> None:
        record = {**record, "last_checked_at": _now_ist_iso()}
        cols = [
            "symbol",
            "resolved_symbol",
            "exchange",
            "listing_date",
            "d1_open",
            "d1_high",
            "d1_low",
            "d1_close",
            "d1_volume",
            "state",
            "entry_date",
            "entry_price",
            "stop_loss",
            "target_2r",
            "risk_per_share",
            "qty_total",
            "qty_rem",
            "realized_pnl",
            "hit_2r",
            "consolidation_days",
            "days_since_listing",
            "last_bar_ts",
            "last_price",
            "last_checked_at",
            "notes",
        ]
        placeholders = ", ".join(["?"] * len(cols))
        updates = ", ".join([f"{c}=excluded.{c}" for c in cols if c != "symbol"])
        values = [record.get(c) for c in cols]

        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO watched_ipos ({", ".join(cols)})
                VALUES ({placeholders})
                ON CONFLICT(symbol) DO UPDATE SET {updates}
                """,
                values,
            )

    def log_event(
        self,
        symbol: str,
        event_type: str,
        price: float,
        qty: int,
        stop_loss: float = 0.0,
        r_multiple: float = 0.0,
        pnl_inr: float = 0.0,
        details: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trade_events
                (symbol, event_type, price, qty, stop_loss, r_multiple, pnl_inr, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol.upper(),
                    event_type,
                    round(price, 2),
                    int(qty),
                    round(stop_loss, 2),
                    round(r_multiple, 2),
                    round(pnl_inr, 2),
                    details,
                    _now_ist_iso(),
                ),
            )

    def list_events(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trade_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def reset_symbol(self, symbol: Optional[str] = None) -> int:
        with self._connect() as conn:
            if symbol:
                cur = conn.execute("DELETE FROM watched_ipos WHERE symbol = ?", (symbol.upper(),))
                conn.execute("DELETE FROM trade_events WHERE symbol = ?", (symbol.upper(),))
                return cur.rowcount
            cur = conn.execute("DELETE FROM watched_ipos")
            conn.execute("DELETE FROM trade_events")
            return cur.rowcount
