# Signal-Based Backtester — Architecture

## Overview

A **trade-driven**, minute-by-minute backtesting engine. Unlike the portfolio backtester (which owns signal generation, portfolio construction, and rebalancing), this engine executes discrete trades defined by a signal sheet. Multiple trades can overlap. P&L is tracked per-leg per-minute and aggregated daily.

---

## Signal Sheet Schema

The engine consumes a DataFrame (generated internally or loaded from CSV) with this schema:

```
timestamp | ticker | entry_long | exit_long | entry_short | exit_short | instrument | strike | expiry | weight
```

| Column        | Type      | Description                                                  |
|---------------|-----------|--------------------------------------------------------------|
| `timestamp`   | datetime  | Bar timestamp when the signal fires                          |
| `ticker`      | str       | Symbol — `"NIFTY"`, `"BANKNIFTY"`, `"RELIANCE"`, etc.       |
| `entry_long`  | 0/1       | Enter long position                                          |
| `exit_long`   | 0/1       | Exit long position                                           |
| `entry_short` | 0/1       | Enter short position                                         |
| `exit_short`  | 0/1       | Exit short position                                          |
| `instrument`  | str       | `"FUT"`, `"CASH"`, `"CE"`, `"PE"` — which leg this signal targets |
| `strike`      | float/NaN | Explicit strike (for options). NaN = use OTM% to auto-select |
| `expiry`      | str/NaN   | `"cm"`, `"nm"`, `"fm"`, `"cw"`, `"nw"`. NaN = use default   |
| `weight`      | float     | Portfolio weight for this signal (0.0–1.0). Default = 1.0    |

**Examples:**

```
# Simple: go long NIFTY futures
timestamp=2025-01-15 10:15:00, ticker=NIFTY, entry_long=1, instrument=FUT, expiry=cm

# Exit that long
timestamp=2025-01-17 14:30:00, ticker=NIFTY, exit_long=1, instrument=FUT

# Enter short with a specific option
timestamp=2025-01-20 09:30:00, ticker=NIFTY, entry_short=1, instrument=PE, strike=24000, expiry=cw

# Multi-leg: long futures + buy protective put (two rows, same timestamp)
timestamp=2025-01-15 10:15:00, ticker=NIFTY, entry_long=1, instrument=FUT, expiry=cm, weight=1.0
timestamp=2025-01-15 10:15:00, ticker=NIFTY, entry_long=1, instrument=PE, expiry=cm, weight=1.0
```

---

## Execution Delay

All signals are subject to a configurable delay:

```
signal fires at 10:15:00  +  execution_delay_minutes=2  →  actual execution at 10:17:00
```

- The engine fetches the price at the **delayed** timestamp, not the signal timestamp.
- Applies to both entries and exits.
- Delay is in minutes (integer). Default = 0.

---

## Module Structure

```
backtest/
├── signal_bt/                          # NEW: signal-based backtester package
│   ├── __init__.py
│   ├── config.py                       # SignalBacktestConfig + SignalStrategyParams
│   ├── signal_loader.py                # Load / validate signal sheet (CSV or DataFrame)
│   ├── data_fetcher.py                 # Unified MBM data fetcher (FnO + Cash + Greeks)
│   ├── trade.py                        # Trade + TradeLeg (open position tracking)
│   ├── trade_manager.py                # Open/close trades, track active positions
│   ├── rolling.py                      # FUT contract rolling logic (TTM < N)
│   ├── corp_actions.py                 # Equity corp action handling (reuse from portfolio)
│   ├── engine.py                       # Main MBM loop
│   ├── metrics.py                      # Per-trade + daily metrics (extend portfolio metrics)
│   └── output.py                       # Trade log, daily PnL, sweep results
│
├── instruments/                        # REUSE: Leg, Strategy (from portfolio backtester)
├── execution/                          # REUSE: costs.py, sizing.py, slippage.py
├── data/                               # REUSE: fno_fetcher.py, cash_fetcher.py, data_loader.py
└── sweep/                              # REUSE: parameter_sweep.py (with new config class)
```

---

## File-by-File Spec

### 1. `signal_bt/config.py`

Two config classes, mirroring the portfolio backtester's split:

```python
@dataclass
class SignalBacktestConfig:
    """Fixed per run."""
    # Date range
    start_date: str = "2025-01-01"
    end_date: str = "2025-03-28"

    # Capital
    initial_capital: float = 10_000_000

    # Data interval for the MBM loop
    bar_interval: str = "1m"                     # "1m", "5m", "15m", "1h"

    # Execution delay
    execution_delay_minutes: int = 0

    # Default contract expiry (when signal doesn't specify)
    default_expiry: str = "cm"

    # Default OTM offset (when signal doesn't specify a strike)
    default_otm_pct: float = 0.05

    # FUT rolling
    fut_roll_enabled: bool = True
    fut_roll_ttm_days: int = 3                   # roll when TTM < N calendar days

    # Greeks
    include_greeks: bool = True

    # Corp actions (equity only)
    handle_corp_actions: bool = False

    # Asset type
    asset_type: str = "index"                    # "index" | "equity"

    # File paths (reuse from portfolio config or override)
    cash_close_path: str = r"misc-data\all_fno_adj_cash_close 2.csv"
    # ... other paths as needed

    # Output
    results_dir: str = "signal-bt-results"

    # Trading calendar
    market_open: time = dt_module.time(9, 15, 0)
    market_close: time = dt_module.time(15, 29, 59)


@dataclass
class SignalStrategyParams:
    """Varies per sweep run."""
    # Transaction costs
    transaction_cost_bps: float = 7.0            # 7 bps round-trip

    # Signal source
    signal_source: str = "csv"                   # "csv" | "internal"
    signal_csv_path: str = ""

    # Internal signal gen params (when signal_source == "internal")
    ema_span: int = 50
    signal_timeframe: str = "1h"                 # timeframe for signal generation

    # Hedge / overlay params (optional)
    hedge_enabled: bool = False
    hedge_otm_pct: float = 0.03
    hedge_expiry: str = "cm"
    hedge_entry_time: time = dt_module.time(15, 14, 59)
    hedge_exit_time: time = dt_module.time(9, 30, 59)
```

---

### 2. `signal_bt/signal_loader.py`

Loads, validates, and normalises the signal sheet.

```python
class SignalLoader:
    """Load signals from CSV or accept a pre-built DataFrame."""

    def load_csv(self, path: str) -> pd.DataFrame:
        """Read CSV → validate schema → sort by timestamp → return."""

    def from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate an in-memory DataFrame."""

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Checks:
        - Required columns present
        - entry/exit columns are 0/1
        - No simultaneous entry_long + entry_short on same ticker+timestamp
        - Fill NaN weights with 1.0
        - Fill NaN expiry with config default
        - Sort by timestamp
        """

    def apply_execution_delay(self, df: pd.DataFrame, delay_minutes: int) -> pd.DataFrame:
        """
        Shift all signal timestamps forward by delay_minutes.
        This is the EFFECTIVE execution time.
        """
        df = df.copy()
        df["execution_time"] = df["timestamp"] + pd.Timedelta(minutes=delay_minutes)
        return df
```

---

### 3. `signal_bt/data_fetcher.py`

Unified data layer for the MBM engine. Wraps `FnOFetcher` and `CashFetcher` with caching and greek extraction.

```python
class SignalDataFetcher:
    """
    Fetch price data at specific timestamps.

    Caches per (ticker, date, expiry, kind) to avoid redundant API calls.
    """
    def __init__(self, cfg: SignalBacktestConfig):
        from marketdata.fno_service import FnO
        self._svc = FnO()
        self.cfg = cfg
        self._cache = {}                      # (ticker, date_str, expiry, kind) → DataFrame

    def get_price_at(
        self, ticker, timestamp, kind="futures", expiry="cm",
    ) -> Optional[dict]:
        """
        Get price + greeks at an exact timestamp.

        Returns dict:
        {
            'close': float,
            'expiry_date': date,
            'ttm': float,
            'forward': float,
            'iv': float,
            'delta': float,
            'gamma': float,
            'theta': float,
            'vega': float,
            'volume': int,
            'oi': int,
            'ticker': str,
        }
        or None if no data.
        """

    def get_option_at(
        self, ticker, timestamp, option_type, strike=None,
        otm_pct=None, ref_price=None, expiry="cm",
    ) -> Optional[dict]:
        """
        Get option price at timestamp.

        Strike resolution:
        1. If strike is provided → use exact strike
        2. If otm_pct + ref_price provided → compute target, find nearest
        3. Fallback → intrinsic value

        Returns same dict shape as get_price_at, plus:
        {
            'strike': float,
            'option_type': str,
            ...greeks...
        }
        """

    def get_atm_iv(self, ticker, timestamp, expiry="nm") -> Optional[float]:
        """ATM implied vol via fno.get_atm_iv()."""

    def _fetch_day_bars(self, ticker, date_str, kind, expiry) -> pd.DataFrame:
        """Fetch + cache full day of bars. Returns cached if available."""

    def find_contract_match(
        self, ticker, timestamp, target_expiry_date, kind="futures",
    ) -> Optional[dict]:
        """
        Find the same contract across expiry labels (fm→nm→cm cascade).
        Used for daily M2M repricing on the correct contract.
        """
        for label in ["fm", "nm", "cm"]:
            result = self.get_price_at(ticker, timestamp, kind, expiry=label)
            if result and result["expiry_date"] == target_expiry_date:
                return result
        return None

    def clear_cache(self):
        self._cache.clear()
```

---

### 4. `signal_bt/trade.py`

Represents a single open trade with one or more legs. Reuses `Leg` and `LegPosition` from the portfolio backtester.

```python
@dataclass
class TradeLeg:
    """One filled leg of a trade."""
    leg: Leg                          # from instruments/leg.py
    entry_price: float
    entry_timestamp: pd.Timestamp
    strike: float = np.nan            # for options
    expiry_date: date = None          # actual contract expiry date
    expiry_label: str = "cm"          # cm/nm/fm/cw/nw

    # Greeks at entry (populated from data_fetcher)
    entry_greeks: dict = field(default_factory=dict)
    # {iv, delta, gamma, theta, vega, forward, ttm, volume, oi}

    # Mutable: updated on exit
    exit_price: float = np.nan
    exit_timestamp: pd.Timestamp = None
    exit_greeks: dict = field(default_factory=dict)

    # Mutable: updated on rolling
    rolled: bool = False
    rolled_from_expiry: str = ""

    def calc_pnl(self, current_price: float, quantity: int) -> float:
        """direction * qty * (current - entry)"""
        return self.leg.direction * quantity * (current_price - self.entry_price)


@dataclass
class Trade:
    """
    A trade = one or more legs entered together on the same signal.

    Tracks: ticker, direction, quantity, all legs, entry/exit times,
    and aggregate P&L.
    """
    trade_id: int
    ticker: str
    direction: int                    # +1 long, -1 short
    quantity: int
    weight: float
    entry_signal_time: pd.Timestamp   # when signal fired
    entry_exec_time: pd.Timestamp     # after execution delay
    legs: List[TradeLeg] = field(default_factory=list)
    status: str = "OPEN"              # OPEN | CLOSED | ROLLED

    # Exit info (filled on close)
    exit_signal_time: pd.Timestamp = None
    exit_exec_time: pd.Timestamp = None
    exit_reason: str = ""

    def calc_total_pnl(self, current_prices: Dict[str, float], qty: int) -> float:
        """Sum of all leg P&Ls given current prices keyed by instrument."""
        return sum(
            leg.calc_pnl(current_prices.get(leg.leg.instrument, leg.entry_price), qty)
            for leg in self.legs
        )

    def calc_mtm_value(self, current_prices: Dict[str, float], qty: int) -> float:
        """Current mark-to-market value of all legs."""
        return sum(
            leg.leg.direction * qty * current_prices.get(leg.leg.instrument, leg.entry_price)
            for leg in self.legs
        )

    def to_trade_log(self) -> Dict[str, Any]:
        """Flatten into a single trade-log row with all legs + greeks."""
        row = {
            "trade_id": self.trade_id,
            "ticker": self.ticker,
            "direction": self.direction,
            "quantity": self.quantity,
            "weight": self.weight,
            "entry_signal_time": self.entry_signal_time,
            "entry_exec_time": self.entry_exec_time,
            "exit_signal_time": self.exit_signal_time,
            "exit_exec_time": self.exit_exec_time,
            "exit_reason": self.exit_reason,
            "status": self.status,
        }
        # Per-leg fields
        for leg in self.legs:
            inst = leg.leg.instrument
            prefix = inst.lower()
            row[f"{prefix}_entry_price"] = leg.entry_price
            row[f"{prefix}_exit_price"] = leg.exit_price
            row[f"{prefix}_strike"] = leg.strike
            row[f"{prefix}_expiry"] = leg.expiry_label
            row[f"{prefix}_expiry_date"] = leg.expiry_date
            row[f"{prefix}_pnl"] = leg.calc_pnl(leg.exit_price, self.quantity) if pd.notna(leg.exit_price) else 0.0
            # Greeks
            for g in ["iv", "delta", "gamma", "theta", "vega", "forward", "ttm"]:
                row[f"{prefix}_entry_{g}"] = leg.entry_greeks.get(g)
                row[f"{prefix}_exit_{g}"] = leg.exit_greeks.get(g)

        # Aggregate
        row["gross_pnl"] = sum(
            leg.calc_pnl(leg.exit_price, self.quantity)
            for leg in self.legs if pd.notna(leg.exit_price)
        )
        return row
```

---

### 5. `signal_bt/trade_manager.py`

Manages the book of open trades.

```python
class TradeManager:
    """
    Maintains open trades and handles entries, exits, and rolling.
    """
    def __init__(self, cfg, data_fetcher, cost_model):
        self.cfg = cfg
        self.data = data_fetcher
        self.cost_model = cost_model
        self.open_trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self._next_id: int = 1

    def enter_trade(
        self, signal_row: pd.Series, exec_time: pd.Timestamp
    ) -> Optional[Trade]:
        """
        Build legs from market data at exec_time and open the trade.

        Logic:
        1. Determine direction from signal (entry_long=1 → +1, entry_short=1 → -1)
        2. Determine instrument from signal row
        3. Fetch price at exec_time (with include_greeks=True)
        4. For options: resolve strike (explicit or OTM%-based)
        5. Compute quantity from weight * capital / price
        6. Build TradeLeg(s) and Trade
        7. Add to open_trades
        """

    def exit_trade(
        self, trade: Trade, exec_time: pd.Timestamp, reason: str = "SIGNAL"
    ) -> Trade:
        """
        Close all legs of a trade at exec_time prices.

        1. Fetch exit prices for each leg
        2. Populate exit_greeks
        3. Compute P&L
        4. Move from open_trades → closed_trades
        5. Return the closed trade for logging
        """

    def find_open_trades(
        self, ticker: str, direction: int = None
    ) -> List[Trade]:
        """Find open trades matching ticker and optionally direction."""

    def mark_to_market(self, timestamp: pd.Timestamp) -> List[dict]:
        """
        Reprice every open trade at the given timestamp.
        Returns list of {trade_id, ticker, direction, mtm_pnl, ...} dicts.
        """

    def check_fut_rolling(self, timestamp: pd.Timestamp) -> List[Trade]:
        """
        For each open trade with a FUT leg:
        1. Check if TTM < cfg.fut_roll_ttm_days
        2. If yes: exit cm leg at current price, enter nm leg at current price
        3. Update the TradeLeg (new expiry, new entry price)
        4. Mark leg as rolled

        Returns list of trades that were rolled.
        """
```

---

### 6. `signal_bt/rolling.py`

FUT contract rolling logic, separated for clarity.

```python
class FuturesRoller:
    """
    Handles futures contract rolling based on TTM.

    Rule: If a FUT leg's TTM (from API data) < N calendar days,
    roll to the next month.

    Rolling means:
    1. Record current P&L on cm leg
    2. Close cm leg at current price
    3. Open nm leg at current price (same quantity, same direction)
    4. The trade continues with the new leg
    """

    def __init__(self, cfg: SignalBacktestConfig, data_fetcher: SignalDataFetcher):
        self.cfg = cfg
        self.data = data_fetcher
        self.roll_map = {"cm": "nm", "nm": "fm", "cw": "nw"}

    def should_roll(self, trade_leg: TradeLeg, timestamp: pd.Timestamp) -> bool:
        """
        Check TTM from the latest data. Returns True if TTM < threshold.
        Only applies to FUT legs.
        """

    def roll(self, trade: Trade, leg_index: int, timestamp: pd.Timestamp) -> dict:
        """
        Execute the roll:
        1. Fetch current cm price → close old leg
        2. Fetch nm price → open new leg
        3. Return roll log entry {old_expiry, new_expiry, roll_price, pnl_on_old_leg, ...}
        """
```

---

### 7. `signal_bt/corp_actions.py`

Thin wrapper around the portfolio backtester's corp action data, adapted for single-equity signal trades.

```python
class SignalCorpActionHandler:
    """
    For equity trades only.

    On each trading day:
    1. Check if any open equity trade's ticker has a corp action today
    2. Dividends on CASH legs → credit income
    3. Large dividends / bonus / splits → close trade, mark for re-entry
       (re-entry handled by trade_manager on next bar)

    Reuses: load_corporate_actions() from portfolio backtester.
    """

    def __init__(self, cfg, corp_actions_df, data_fetcher):
        ...

    def check_and_handle(
        self, open_trades: List[Trade], timestamp: pd.Timestamp
    ) -> Tuple[List[dict], List[Trade]]:
        """
        Returns (log_entries, trades_to_reenter).
        """
```

---

### 8. `signal_bt/engine.py` — The Main Loop

```python
class SignalEngine:
    """
    Minute-by-minute signal execution engine.

    Loop:
    ─────────────────────────────────────────────────────────
    For each trading day in [start_date, end_date]:
      For each bar in the day (at bar_interval):

        1. FUT ROLLING
           Check all open FUT legs → roll if TTM < threshold

        2. CORP ACTIONS (equity only, once per day at open)
           Check dividends/bonus/splits → handle

        3. PROCESS SIGNALS AT THIS TIMESTAMP
           For each signal row where execution_time == this bar:
             - entry_long=1  → enter_trade(direction=+1)
             - entry_short=1 → enter_trade(direction=-1)
             - exit_long=1   → find open longs, exit them
             - exit_short=1  → find open shorts, exit them

        4. MARK-TO-MARKET
           Reprice all open trades → record minute-level P&L

        5. RECORD DAILY ROW (at market close bar only)
           Aggregate all minute M2M into daily summary
    ─────────────────────────────────────────────────────────
    """

    def __init__(
        self,
        cfg: SignalBacktestConfig,
        params: SignalStrategyParams,
        signals_df: pd.DataFrame,               # pre-loaded, with execution_time
        data_fetcher: SignalDataFetcher,
        cost_model: BaseCostModel,
        corp_actions_df: pd.DataFrame = None,    # equity only
    ):
        self.cfg = cfg
        self.params = params
        self.signals = signals_df
        self.data = data_fetcher
        self.trade_mgr = TradeManager(cfg, data_fetcher, cost_model)
        self.roller = FuturesRoller(cfg, data_fetcher) if cfg.fut_roll_enabled else None
        self.corp_handler = (
            SignalCorpActionHandler(cfg, corp_actions_df, data_fetcher)
            if cfg.handle_corp_actions and corp_actions_df is not None
            else None
        )

        # Output accumulators
        self.trade_log: List[dict] = []
        self.daily_pnl_rows: List[dict] = []
        self.mbm_rows: List[dict] = []           # minute-by-minute (optional)
        self.roll_log: List[dict] = []

    def run(self) -> dict:
        """Execute full backtest. Returns results dict."""

        trading_dates = self._get_trading_dates()
        signal_index = self._build_signal_index()
        #  signal_index = {execution_time_timestamp: [signal_rows]}

        for date in trading_dates:
            bars = self._generate_bar_times(date)
            daily_realized = 0.0
            daily_mtm = []

            for bar_time in bars:

                # 1. FUT rolling
                if self.roller:
                    rolled = self.roller.check_all(self.trade_mgr.open_trades, bar_time)
                    self.roll_log.extend(rolled)

                # 2. Corp actions (once per day, at first bar)
                if bar_time == bars[0] and self.corp_handler:
                    corp_logs, reenter = self.corp_handler.check_and_handle(
                        self.trade_mgr.open_trades, bar_time
                    )
                    self.trade_log.extend(corp_logs)

                # 3. Process signals at this bar
                if bar_time in signal_index:
                    for sig_row in signal_index[bar_time]:
                        self._process_signal(sig_row, bar_time)

                # 4. Mark-to-market
                mtm_snapshot = self.trade_mgr.mark_to_market(bar_time)
                daily_mtm.append(mtm_snapshot)

            # 5. Daily row (end of day)
            self._record_daily(date, daily_mtm, daily_realized)

        # Finalize
        return self._build_results()

    def _process_signal(self, sig_row, exec_time):
        """Route a single signal row to enter or exit."""
        ticker = sig_row["ticker"]

        if sig_row.get("entry_long", 0) == 1:
            trade = self.trade_mgr.enter_trade(sig_row, exec_time)
            if trade:
                self.trade_log.append({"type": "ENTRY", **trade.to_trade_log()})

        if sig_row.get("entry_short", 0) == 1:
            trade = self.trade_mgr.enter_trade(sig_row, exec_time)
            if trade:
                self.trade_log.append({"type": "ENTRY", **trade.to_trade_log()})

        if sig_row.get("exit_long", 0) == 1:
            for trade in self.trade_mgr.find_open_trades(ticker, direction=+1):
                closed = self.trade_mgr.exit_trade(trade, exec_time, reason="SIGNAL_EXIT")
                self.trade_log.append({"type": "EXIT", **closed.to_trade_log()})

        if sig_row.get("exit_short", 0) == 1:
            for trade in self.trade_mgr.find_open_trades(ticker, direction=-1):
                closed = self.trade_mgr.exit_trade(trade, exec_time, reason="SIGNAL_EXIT")
                self.trade_log.append({"type": "EXIT", **closed.to_trade_log()})

    def _build_signal_index(self) -> Dict[pd.Timestamp, List[pd.Series]]:
        """Group signals by execution_time for O(1) lookup in the loop."""

    def _generate_bar_times(self, date) -> List[pd.Timestamp]:
        """Generate bar timestamps for one day at bar_interval."""

    def _get_trading_dates(self) -> List[date]:
        """Trading calendar between start and end date."""

    def _record_daily(self, date, mtm_snapshots, realized_pnl):
        """Aggregate minute M2M into one daily PnL row."""

    def _build_results(self) -> dict:
        """Package all outputs into the results dict."""
```

---

### 9. `signal_bt/metrics.py`

Extends the portfolio backtester's `compute_metrics` with per-trade stats.

```python
def compute_signal_metrics(
    df_daily: pd.DataFrame,
    df_trades: pd.DataFrame,
    initial_capital: float,
) -> dict:
    """
    Computes:
    - All portfolio metrics (return, sharpe, drawdown, calmar)
    - Per-trade: avg P&L, median holding time, win rate by direction
    - Average hedge cost (if hedges present)
    - Rolling stats (how many rolls, avg roll P&L impact)
    """
```

---

### 10. `signal_bt/output.py`

```python
def save_signal_run_results(results: dict, results_dir: str):
    """
    Saves:
    - trade_log.csv          (one row per trade, all legs + greeks)
    - daily_pnl.csv          (one row per day)
    - mbm_pnl.csv            (one row per minute, optional)
    - roll_log.csv           (FUT rolling events)
    - summary_metrics.json
    """
```

---

## Data Flow

```
                         ┌──────────────────┐
                         │  Signal Source    │
                         │  (CSV or EMA gen) │
                         └────────┬─────────┘
                                  │
                           signal_loader.py
                           (validate + delay)
                                  │
                                  ▼
                    ┌─────────────────────────────┐
                    │     SignalEngine.run()       │
                    │     (MBM loop)               │
                    │                              │
                    │  ┌─ rolling.py ◄── TTM check │
                    │  ├─ corp_actions.py (equity)  │
                    │  ├─ trade_manager.py          │
                    │  │    ├─ enter_trade()        │
                    │  │    ├─ exit_trade()         │
                    │  │    └─ mark_to_market()     │
                    │  └─ data_fetcher.py           │
                    │       (FnO API + cache)       │
                    └──────────────┬────────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    │         Output               │
                    ├─ trade_log.csv (+ greeks)    │
                    ├─ daily_pnl.csv               │
                    ├─ mbm_pnl.csv                 │
                    ├─ roll_log.csv                │
                    └─ summary_metrics.json         │
                    └──────────────────────────────┘
```

---

## Reuse Matrix

| Component                        | Source                          | Changes Needed          |
|----------------------------------|---------------------------------|-------------------------|
| `Leg`, `LegPosition`            | `instruments/leg.py`            | None                    |
| `Strategy`, `from_vector()`     | `instruments/strategy.py`       | None                    |
| `FnOFetcher` (API wrapper)      | `data/fno_fetcher.py`           | None (used internally by SignalDataFetcher) |
| `CashFetcher`                   | `data/cash_fetcher.py`          | None                    |
| `BaseCostModel`, `FlatBPS`      | `execution/costs.py`            | None                    |
| `compute_quantity`              | `execution/sizing.py`           | None                    |
| `generate_param_grid`, `run_sweep` | `sweep/parameter_sweep.py`   | Accept new config class |
| `load_corporate_actions`        | `data/corp_actions.py`          | None                    |
| `compute_metrics`               | `metrics/performance.py`        | Extended in signal_bt/metrics.py |
| `get_option_price`, `select_strike` | `data/fno_fetcher.py`       | None                    |

---

## Key Differences from Portfolio Backtester

| Aspect              | Portfolio Backtester              | Signal Backtester                    |
|---------------------|-----------------------------------|--------------------------------------|
| Loop granularity    | Daily                             | Minute-by-minute                     |
| Trade source        | Generated by engine (signal+rank) | External sheet or pluggable generator|
| Position lifecycle  | Enter all → hold → exit all       | Individual entry/exit per signal     |
| Overlapping trades  | No (one position per ticker)      | Yes (multiple trades can coexist)    |
| P&L tracking        | Portfolio NAV                     | Per-trade + daily aggregation        |
| Instruments per trade| Fixed per strategy               | Per-signal (any leg combination)     |
| Contract rolling    | Label-based (cm/nm at rebalance)  | TTM-based continuous rolling         |
| Corp actions        | Portfolio-wide                    | Per-trade (equity only)              |
| Execution timing    | Fixed time per day                | Any bar + configurable delay         |
| Greeks in output    | No                                | Yes (entry + exit)                   |

---

## Example Usage: main_signal.py

```python
from backtest.signal_bt.config import SignalBacktestConfig, SignalStrategyParams
from backtest.signal_bt.signal_loader import SignalLoader
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.engine import SignalEngine
from backtest.execution.costs import FlatBPS

cfg = SignalBacktestConfig(
    start_date="2024-01-01",
    end_date="2025-03-28",
    bar_interval="1m",
    execution_delay_minutes=2,
    fut_roll_ttm_days=3,
    include_greeks=True,
)

params = SignalStrategyParams(
    signal_source="csv",
    signal_csv_path="my_signals.csv",
    transaction_cost_bps=7.0,
)

# Load signals
loader = SignalLoader(cfg)
signals_df = loader.load_csv(params.signal_csv_path)
signals_df = loader.apply_execution_delay(signals_df, cfg.execution_delay_minutes)

# Data + engine
data = SignalDataFetcher(cfg)
cost_model = FlatBPS(params.transaction_cost_bps)

engine = SignalEngine(
    cfg=cfg,
    params=params,
    signals_df=signals_df,
    data_fetcher=data,
    cost_model=cost_model,
)

results = engine.run()
```
