"""Mainboard IPO universe discovery for NSE & BSE India (past N days)."""

from datetime import datetime, timedelta
import io
import re
from typing import Any
from zoneinfo import ZoneInfo

import bs4
import httpx
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def fetch_mainboard_ipos(lookback_days: int = 365) -> list[dict[str, Any]]:
    """Fetch all Indian Mainboard IPOs listed in the past `lookback_days` with NSE/BSE symbols."""
    end_dt = pd.Timestamp(datetime.now(IST).date())
    start_dt = end_dt - timedelta(days=lookback_days)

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

    years_needed = sorted({start_dt.year, end_dt.year})
    raw_items: list[dict[str, Any]] = []
    for yr in years_needed:
        fy = f"{yr}-{str(yr + 1)[-2:]}"
        url = f"https://webnodejs.chittorgarh.com/cloud/report/data-read/82/1/12/{yr}/{fy}/0/mainboard/0"
        resp = client.get(url)
        resp.raise_for_status()
        raw_items.extend(resp.json().get("reportTableData", []))

    ipos: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        ld = str(item.get("Listing Date", "")).strip()
        if not ld:
            continue
        dt = pd.to_datetime(ld, errors="coerce")
        if pd.isna(dt) or not (start_dt <= dt <= end_dt):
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

        if comp_name not in ipos:
            ipos[comp_name] = {
                "symbol": symbol,
                "company": comp_name,
                "listing_date": str(dt.date()),
                "issue_price": item.get("Issue Price (Rs.)", ""),
                "issue_size_cr": item.get("Total Issue Amount (Incl.Firm reservations) (Rs.cr.)", ""),
                "lot_size": 1,
            }

    return sorted(ipos.values(), key=lambda x: x["listing_date"])
