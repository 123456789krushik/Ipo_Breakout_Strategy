# NSE & BSE IPO Day-1 Breakout Strategy

Automated scanner and backtester for recently listed **NSE (`.NS`)** and **BSE (`.BO`)** IPO stocks using `yfinance`.

## Strategy Rules
1. **Anchor**: Automatically extracts the **IPO Day-1** candle (`D1_High`, `D1_Low`).
2. **Entry**: Triggers `BUY` when price crosses above `D1_High` (with `0.1%` buffer) within the listing window (`max_days_since_listing`, default `30`), subject to gap-up (`<= 4%`) and Day-1 range (`<= 20%`) risk filters.
3. **Stop Loss**: Placed strictly below `D1_Low` (`D1_Low - 0.05` tick). Position size is calculated by fixed INR risk per trade.
4. **Target Open (Minimum 1:2)**:
   - Holds full position until `1:2` (`Entry + 2 * Risk`).
   - Once `1:2` is hit, books `50%` (configurable via `--partial-2r`, set `0.0` to trail 100%) and moves SL to `+1R` (`+1.5R` if 100% open), trailing upward via `EMA10(Low)` / `Prev Low` / `ATR` with **no upper target cap**.

## Quick Commands (Windows PowerShell)

```powershell
# 1. Backtest a watchlist on NSE/BSE historical data
.\venv\Scripts\python.exe -m ipo_strategy.cli backtest --watchlist ipo_strategy\watchlist.json --period 1y

# 2. Backtest custom tickers with 100% open trailing after 1:2
.\venv\Scripts\python.exe -m ipo_strategy.cli backtest --tickers SWIGGY WAAREEENER NTPCGREEN --partial-2r 0.0

# 3. Run a live/paper scan on recent IPOs (persists state in ipo_strategy/ipo_state.db)
.\venv\Scripts\python.exe -m ipo_strategy.cli scan --watchlist ipo_strategy\watchlist.json

# 4. Poll every 60 seconds during NSE/BSE market hours (09:15-15:30 IST)
.\venv\Scripts\python.exe -m ipo_strategy.cli scan --watchlist ipo_strategy\watchlist.json --watch 60 --notify

# 5. Inspect current positions & trade log
.\venv\Scripts\python.exe -m ipo_strategy.cli status

# 6. Launch interactive Web Dashboard (http://127.0.0.1:8050)
.\venv\Scripts\python.exe -m ipo_strategy.cli serve --port 8050
```

## Deploy for a Public Link

1. **Render (Free 1-Click via `render.yaml`)**:
   - Push this repo to GitHub.
   - Go to [Render Dashboard](https://dashboard.render.com/) -> **New +** -> **Blueprint** -> connect your GitHub repo (`render.yaml` is at repo root).
   - Render builds from `ipo_strategy/requirements.txt` and gives you a live `https://ipo-day1-breakout-studio.onrender.com` URL.
2. **Docker / Railway / Fly.io**:
   - Build & run using `ipo_strategy/Dockerfile`:
     ```bash
     docker build -f ipo_strategy/Dockerfile -t ipo-breakout-studio .
     docker run -p 8050:8050 ipo-breakout-studio
     ```
3. **Same Wi-Fi / LAN Access**:
   ```powershell
   .\venv\Scripts\python.exe -m ipo_strategy.cli serve --host 0.0.0.0 --port 8050
   ```
