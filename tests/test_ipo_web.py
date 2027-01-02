"""API tests for the NSE/BSE IPO Day-1 Breakout FastAPI frontend."""

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from ipo_strategy import web
from ipo_strategy.config import StrategyConfig
from tests.test_ipo_strategy import _fetched


def test_dashboard_and_health():
    client = TestClient(web.app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    html = client.get("/")
    assert html.status_code == 200
    assert "IPO Day-1 Breakout Studio" in html.text


def test_watchlist_crud_and_scan_backtest_chart(tmp_path, monkeypatch):
    wl_file = tmp_path / "watchlist.json"
    wl_file.write_text(json.dumps([{"symbol": "MILEGEARS", "lot_size": 1}]), encoding="utf-8")
    db_file = str(tmp_path / "web_state.db")
    reports_dir = str(tmp_path / "reports")

    monkeypatch.setattr(web, "_get_watchlist_path", lambda: wl_file)
    monkeypatch.setattr(web, "_SYNC_CACHE", {"ts": None})

    def fake_build_cfg(params):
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
            partial_exit_at_2r=params.partial_exit_at_2r,
            trail_method=params.trail_method,
            db_path=db_file,
            reports_dir=reports_dir,
        )

    monkeypatch.setattr(web, "_build_cfg", fake_build_cfg)
    monkeypatch.setattr(web, "StrategyConfig", lambda: StrategyConfig(db_path=db_file, reports_dir=reports_dir))

    client = TestClient(web.app)

    with patch(
        "ipo_strategy.web.fetch_mainboard_ipos",
        return_value=[{"symbol": "MILEGEARS", "lot_size": 1, "listing_date": "2026-12-15"}],
    ):
        # Watchlist add, remove & sync-1m
        add_res = client.post("/api/watchlist", json={"symbol": "ATOMBERG", "lot_size": 1})
        assert add_res.status_code == 200
        assert len(add_res.json()["items"]) == 2

        del_res = client.delete("/api/watchlist/ATOMBERG")
        assert del_res.status_code == 200
        assert len(del_res.json()["items"]) == 1

        sync_res = client.post("/api/watchlist/sync-1m?replace=true")
        assert sync_res.status_code == 200
        assert len(sync_res.json()["items"]) == 1

        sample = _fetched(
            "MILEGEARS",
            [
                ("2026-12-15", 227.0, 238.77, 222.0, 230.48, 80000),
                ("2026-12-16", 228.0, 232.60, 220.25, 222.81, 60000),
                ("2026-12-17", 222.0, 231.50, 220.00, 227.37, 55000),
                ("2026-12-18", 227.4, 234.00, 221.10, 229.41, 58000),
                ("2026-12-23", 232.1, 258.70, 230.30, 250.25, 120000),
            ],
        )

        with patch("ipo_strategy.scanner.fetch_ipo_data", return_value=sample), patch(
            "ipo_strategy.backtester.fetch_ipo_data", return_value=sample
        ), patch("ipo_strategy.web.fetch_ipo_data", return_value=sample):
            scan_res = client.post(
                "/api/scan",
                json={"entry_confirmation": "instant_cross", "min_consolidation_days": 2, "recheck": True},
            )
            assert scan_res.status_code == 200
            rows = scan_res.json()["rows"]
            assert len(rows) == 1
            assert rows[0]["state"] == "IN_POSITION"
            assert rows[0]["consolidation_days"] == 3

            bt_res = client.post("/api/backtest", json={"period": "3mo", "save_report": True})
            assert bt_res.status_code == 200
            assert bt_res.json()["trades_taken"] == 1

            with patch("ipo_strategy.web.fetch_mainboard_ipos", return_value=[{"symbol": "MILEGEARS", "lot_size": 1}]):
                bt1y_res = client.post("/api/backtest", json={"use_mainboard_1y": True, "save_report": False})
                assert bt1y_res.status_code == 200
                assert bt1y_res.json()["trades_taken"] == 1

            chart_res = client.get("/api/stock/MILEGEARS?interval=1h")
            assert chart_res.status_code == 200
            assert chart_res.json()["d1_high"] == 238.77
            assert len(chart_res.json()["candles"]) == 5

    reset_res = client.post("/api/reset", json={})
    assert reset_res.status_code == 200
    assert reset_res.json()["deleted"] == 1
