# Signal Backtester: User Guide

This guide explains how to use the **Signal Backtester** to simulate trading strategies.


### Step 1: Prepare Your Signals (The Input)
The backtester needs to know **when** to trade and **what** to trade. You provide this in a specific format (CSV file).

**Columns You Need:**
1.  **timestamp**: Date and time of the signal (e.g., `2025-01-15 10:15:59`).
2.  **ticker**: The symbol name (e.g., `NIFTY`, `BANKNIFTY`, `RELIANCE`).
3.  **Action Columns** (Set these to `1` to activate, `0` otherwise):
    *   `entry_long`: Buy to open.
    *   `exit_long`: Sell to close.
    *   `entry_short`: Sell to open (short selling).
    *   `exit_short`: Buy to cover.
4.  **instrument**: What to trade (`FUT`, `CE`, `PE`, `CASH`).
5.  **expiry** (Optional): `cm` (Current Month), `nm` (Next Month). Leave blank for default (`cm`).
6.  **strike** (Optional): For options. Leave blank for auto-selection (ATM/OTM).
7.  **weight** (Optional): How much to bet. Default is `1.0` (100% of allocation).

**Example CSV Row:**
*   You want to **Buy NIFTY Futures** on **Jan 15th at 10:15 AM**:
    *   `timestamp`: 2025-01-15 10:15:59        
    *   `ticker`: NIFTY
    *   `entry_long`: 1
    *   `instrument`: FUT

### Step 2: Configure the Settings
Open `backtest/signal_bt/config.py`. This is the control panel.

**Key Settings to Check:**
*   **`start_date` / `end_date`**: The period you want to test.
*   **`initial_capital`**: How much money you start with (e.g., `10,000,000`).
*   **`execution_delay_minutes`**: Real-world delay. If your signal comes at 10:00, do you trade at 10:00 or 10:02? Set to `2` for a 2-minute delay.
*   **`transaction_cost_bps`**: Cost per trade. `7.0` means 0.07%.

### Step 3: Run the Backtester
1.  Open your code editor or terminal.
2.  Navigate to the project folder.
3.  Open `backtest/signal_bt/main_signal.py`.
4.  Ensure the `run_from_csv()` function points to your CSV file:
    ```python
    params = SignalStrategyParams(
        signal_source="csv",
        signal_csv_path=r"path/to/your/signals.csv",  # <--- UPDATE THIS PATH
        ...
    )
    ```
5.  Run the file:
    ```bash
    python -m backtest.signal_bt.main_signal
    ```

### Step 4: Analyze Results (The Output)
Go to the `signal-bt-results` folder. You will find:

1.  **`trade_log.csv`**: The "Receipt" for every trade.
    *   Shows entry price, exit price, profit/loss (PnL), and costs for every single trade.
2.  **`daily_pnl.csv`**: Your "Bank Statement".
    *   Shows your total Account Value (NAV) day by day.
    *   Check `drawdown` to see the worst decline from the peak.
3.  **`summary_metrics.json`**: The "Report Card".
    *   **CAGR**: Annualized return (Higher is better).
    *   **Sharpe Ratio**: Return vs. Risk (Higher is better, >1 is good).
    *   **Max Drawdown**: Worst loss percentage (Lower is better).

---

##  Important Nuances

### 1. The "Signal" vs. "Execution" Time
*   **Signal Time**: When your logic says "Buy".
*   **Execution Time**: When the trade actually happens.
*   *Why it matters:* If you set `execution_delay_minutes = 2`, the backtester looks at prices **2 minutes after** your timestamp. This is more realistic than instant fills.

### 2. Option Strikes
*   If you don't specify a `strike` in the CSV, the engine picks one for you based on `default_otm_pct` (e.g., 5% Out-of-the-Money).
*   If you *do* specify a strike (e.g., `24500`), it will try to find that specific option.

### 3. Weights & Sizing
*   The `weight` column controls position size.
*   `weight = 1.0` means "Use 100% of the allocated capital for this trade".
*   If you have overlapping trades, manage your weights (e.g., 0.5 for Trade A, 0.5 for Trade B).


