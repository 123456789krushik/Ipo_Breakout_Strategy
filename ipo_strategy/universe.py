"""Mainboard IPO universe discovery for NSE & BSE India (past N days)."""

from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import bs4
import httpx
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
CATALOG_PATH = Path(__file__).resolve().parent / "mainboard_catalog.json"


def _indian_fy_for_date(dt: pd.Timestamp) -> str:
    """Return Indian FY string like '2026-27' for a given date."""
    start_year = dt.year if dt.month >= 4 else dt.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def _load_seed_catalog() -> dict[str, dict[str, Any]]:
    """Load bundled historical Mainboard IPO catalog (handles archive year-rollover)."""
    if not CATALOG_PATH.exists():
        return {}
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {str(item["company"]): dict(item) for item in raw if item.get("company")}


def fetch_mainboard_ipos(lookback_days: int = 365) -> list[dict[str, Any]]:
    """Fetch all Indian Mainboard IPOs listed in the past `lookback_days` with NSE/BSE symbols."""
    end_dt = pd.Timestamp(datetime.now(IST).date())
    start_dt = end_dt - timedelta(days=lookback_days)

    ipos: dict[str, dict[str, Any]] = _load_seed_catalog()

    client = httpx.Client(
        headers={"User-Agent": "Mozilla/5.0"},
        follow_redirects=True,
        timeout=25.0,
    )

    # Secondary ISIN -> NSE Symbol map from official NSE EQUITY_L.csv
    isin_to_nse: dict[str, str] = {}
    try:
        nse_r = client.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv")
        if nse_r.status_code == 200:
            nse_df = pd.read_csv(io.StringIO(nse_r.text))
            nse_df.columns = [c.strip() for c in nse_df.columns]
            isin_to_nse = dict(
                zip(
                    nse_df["ISIN NUMBER"].astype(str).str.strip(),
                    nse_df["SYMBOL"].astype(str).str.strip(),
                )
            )
    except Exception:
        pass

    # Query Chittorgarh for current & recent dates to merge new listings (e.g. Dec 2026 / Jan 2027+)
    queries = sorted(
        {
            (end_dt.year, _indian_fy_for_date(end_dt), end_dt.month),
            (2026, "2026-27", 12),
            (start_dt.year, _indian_fy_for_date(start_dt), 12),
        }
    )
    raw_items: list[dict[str, Any]] = []
    for yr, fy, month in queries:
        url = f"https://webnodejs.chittorgarh.com/cloud/report/data-read/82/1/{month}/{yr}/{fy}/0/mainboard/0"
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                raw_items.extend(resp.json().get("reportTableData", []))
        except Exception:
            continue

    for item in raw_items:
        ld = str(item.get("Listing Date", "")).strip()
        if not ld:
            continue
        dt = pd.to_datetime(ld, errors="coerce")
        if pd.isna(dt):
            continue

        comp_name = bs4.BeautifulSoup(item.get("Company", ""), "lxml").get_text(" ", strip=True)
        comp_name = re.sub(r"\s+(O|C|U|L)$", "", comp_name).strip()
        isin = str(item.get("~isin", "") or "").strip()
        nse_sym = str(item.get("~nse_symbol", "") or "").strip() or isin_to_nse.get(isin, "")
        bse_code = str(item.get("~bse_script_code", "") or "").strip()

        if nse_sym:
            symbol = nse_sym
        elif bse_code:
            symbol = f"{bse_code}.BO"
        else:
            symbol = comp_name

        if comp_name and comp_name not in ipos:
            ipos[comp_name] = {
                "symbol": symbol,
                "company": comp_name,
                "listing_date": str(dt.date()),
                "issue_price": item.get("Issue Price (Rs.)", ""),
                "issue_size_cr": item.get("Total Issue Amount (Incl.Firm reservations) (Rs.cr.)", ""),
                "lot_size": 1,
            }

    filtered: list[dict[str, Any]] = []
    for entry in ipos.values():
        dt = pd.to_datetime(entry.get("listing_date", ""), errors="coerce")
        if pd.notna(dt) and (start_dt <= dt <= end_dt):
            filtered.append(entry)

    return sorted(filtered, key=lambda x: x["listing_date"])
