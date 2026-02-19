# Modular Backtesting Engine

---

## 1. Module Structure

```
backtest/
├── config.py                  # All configuration + parameter grid definitions
├── data/
│   ├── __init__.py
│   ├── data_loader.py         # Expiry, constituents, cash prices, Nifty index
│   ├── corp_actions.py        # Dividends, bonus, splits loading + processing
│   └── fno_fetcher.py         # FnO data fetch, name changes, contract resolution
├── instruments/
│   ├── __init__.py
│   ├── leg.py                 # Leg class (instrument_type, direction, otm_offset, expiry_cycle)
│   ├── strategy.py            # Strategy = list of Legs, e.g. [+FUT, +PE, -CE]
│   └── contract_manager.py    # Expiry cycle resolution (cm/nm/fm, cw/nw/cm/nm/fm)
├── signals/
│   ├── __init__.py
│   ├── base.py                # Abstract signal interface
│   ├── momentum.py            # Current momentum signal
│   └── weighting.py           # equal_weight / signal_weight / custom 
├── execution/
│   ├── __init__.py
│   ├── costs.py               # Transaction cost models (flat bps, tiered, etc.)
│   ├── slippage.py            # Slippage models (fixed, pct, volume-based)
│   └── sizing.py              # Position sizing (notional-based, risk-based, etc.)
├── portfolio/
│   ├── __init__.py
│   ├── position.py            # Position dataclass (tracks all legs, entry info)
│   ├── portfolio.py           # Portfolio class (holds positions, cash ledger)
│   └── corp_action_handler.py # Exit + pending re-entry logic for div/bonus/split
├── engine/
│   ├── __init__.py
│   ├── backtest.py            # Main BacktestEngine class (the orchestrator)
│   └── regime.py              # Regime detection (EMA-based, pluggable)
├── metrics/
│   ├── __init__.py
│   └── performance.py         # CAGR, MDD, Sharpe, Calmar, win rates, regime stats
├── sweep/
│   ├── __init__.py
│   └── parameter_sweep.py     # Grid generation, execution (sequential + parallel hooks)
├── output/
│   ├── __init__.py
│   └── standardized.py        # Standardized trade_log and daily_pnl DataFrames
└── main.py                    # Entry point
```

---

## 2. Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           config.py                                     │
│  Dates, Capital, Param Grid, File Paths, Trade Times, OTM Offsets       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                       │
│                                                                         │
│  data_loader.py          corp_actions.py         fno_fetcher.py         │
│  ┌─────────────┐        ┌──────────────┐        ┌──────────────────┐    │
│  │ load_expiry()│        │ load_divs()  │        │ fetch_fno_data() │   │
│  │ load_constit │        │ load_bonus() │        │ get_old_name()   │   │
│  │ load_cash()  │        │ load_splits()│        │                  │   │
│  │ load_nifty() │        │ shift_exdate │        │                  │   │
│  └──────┬──────┘        └──────┬───────┘        └────────┬─────────┘    │
└─────────┼──────────────────────┼─────────────────────────┼───────────── ┘
          │                      │                         │
          ▼                      ▼                         │
┌─────────────────────────────────────┐                    │
│         SIGNAL LAYER                │                    │
│                                     │                    │
│  base.py (ABC)                      │                    │
│    ├── momentum.py                  │                    │
│    ├── value.py  (future)           │                    │
│    └── custom.py (future)           │                    │
│                                     │                    │
│  Output: signal_df                  │                    │
│  ┌────────────────────────────┐     │                    │
│  │ date | ticker | direction  │     │                    │
│  │      | signal | weight     │     │                    │
│  └────────────────────────────┘     │                    │
│                                     │                    │
│  weighting.py                       │                    │
│    equal_weight() / signal_weight() │                    │
└──────────────────┬──────────────────┘                    │
                   │                                       │
                   ▼                                       │
┌──────────────────────────────────────────────────────────┼─────────────┐
│                    INSTRUMENTS LAYER                     │             │
│                                                          │             │
│  leg.py                                                  │             │
│  ┌──────────────────────────────────────────────┐        │             │
│  │ Leg(type=FUT, dir=+1, otm=0, expiry='cm')    │        │             │
│  │ Leg(type=PE,  dir=+1, otm=0.05, expiry='cm') │        │             │
│  │ Leg(type=CE,  dir=-1, otm=0.05, expiry='cm') │        │             │
│  └──────────────────────────────────────────────┘        │             │
│                                                          │             │
│  strategy.py                                             │             │
│  ┌──────────────────────────────────────────────┐        │             │
│  │ LongCollar  = [+FUT, +PE_5%, -CE_5%]         │◄───────┘             │
│  │ ShortCollar = [-FUT, +CE_5%, -PE_5%]         │  (fetches FnO data)  │
│  │ NakedLong   = [+FUT]                         │                      │
│  │ Custom      = user-defined leg list          │                      │
│  └──────────────────────────────────────────────┘                      │
│                                                                        │
│  contract_manager.py                                                   │
│  ┌──────────────────────────────────────────────┐                      │
│  │ resolve_expiry(date, rebal_freq, kind)       │                      │
│  │   FUT:  cm / nm / fm                         │                      │
│  │   OPT:  cw / nw / cm / nm / fm               │                      │
│  │ rollover_label(pos, crossed_expiry)          │                      │
│  │ get_next_expiry(date, kind='monthly'/'weekly')│                     │
│  └──────────────────────────────────────────────┘                      │
└────────────────────────────┬───────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    EXECUTION LAYER                                       │
│                                                                         │
│  costs.py              slippage.py            sizing.py                 │
│  ┌──────────────┐     ┌──────────────┐       ┌──────────────────┐      │
│  │ FlatBPS(bps) │     │ FixedSlip(%) │       │ notional_sizing()│      │
│  │ TieredBPS()  │     │ VolumeSlip() │       │ risk_sizing()    │      │
│  │ ZeroCost()   │     │ ZeroSlip()   │       │ equal_alloc()    │      │
│  └──────────────┘     └──────────────┘       └──────────────────┘      │
│                                                                         │
│  Applied uniformly:  effective_price = price ± slippage                 │
│                      net_cost = gross_cost + txn_cost                   │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    PORTFOLIO LAYER                                       │
│                                                                         │
│  position.py                                                            │
│  ┌──────────────────────────────────────────────┐                      │
│  │ @dataclass Position:                         │                      │
│  │   ticker, side, entry_date, quantity          │                      │
│  │   legs: List[LegPosition]  ← entry prices    │                      │
│  │   entry_value, regime, contract_label         │                      │
│  │                                               │                      │
│  │   calc_exit_pnl(current_prices) → PnLBreakdown│                     │
│  │   calc_mtm(current_prices) → unrealized_pnl  │                      │
│  └──────────────────────────────────────────────┘                      │
│                                                                         │
│  portfolio.py                                                           │
│  ┌──────────────────────────────────────────────┐                      │
│  │ Portfolio:                                    │                      │
│  │   cash_ledger (tracks every in/out)           │                      │
│  │   long_positions: Dict[str, Position]         │                      │
│  │   short_positions: Dict[str, Position]        │                      │
│  │                                               │                      │
│  │   enter(ticker, side, legs, qty, cost)        │                      │
│  │   exit(ticker) → PnLBreakdown                 │                      │
│  │   mark_to_market(prices) → NAV                │                      │
│  │   pending_reentries: Dict                     │                      │
│  └──────────────────────────────────────────────┘                      │
│                                                                         │
│  corp_action_handler.py                                                 │
│  ┌──────────────────────────────────────────────┐                      │
│  │ handle_dividend(portfolio, ticker, div/sh)    │                      │
│  │   small div (<2%) → skip (no futures adj)     │                      │
│  │   large div (≥2%) → exit + pending re-entry   │                      │
│  │ handle_bonus_split(portfolio, ticker)          │                     │
│  │   → always exit + pending re-entry            │                      │
│  └──────────────────────────────────────────────┘                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    ENGINE LAYER (Orchestrator)                           │
│                                                                         │
│  backtest.py — class BacktestEngine                                     │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                                                                  │   │
│  │  for each trading_day:                                           │   │
│  │    1. contract_manager.rollover_if_needed(portfolio)              │   │
│  │    2. regime = regime_detector.detect(current_date)               │   │
│  │    3. if is_rebalance_day:                                       │   │
│  │         a. portfolio.exit_all(fno_data, costs)     → trade_log   │   │
│  │         b. signals = signal_gen.generate(date)                   │   │
│  │         c. longs, shorts = signals.select(top_n, regime)         │   │
│  │         d. for each ticker:                                      │   │
│  │              strategy.build_legs(ticker, fno_data)               │   │
│  │              sizing.calc_quantity(allocation, price)              │   │
│  │              portfolio.enter(ticker, legs, qty)    → trade_log   │   │
│  │    4. else:                                                      │   │
│  │         a. portfolio.process_reentries(fno_data)   → trade_log   │   │
│  │         b. corp_handler.check_and_handle(date)     → trade_log   │   │
│  │    5. nav = portfolio.mark_to_market(fno_data)     → daily_pnl   │   │
│  │                                                                  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  regime.py                                                              │
│  ┌──────────────────────────────────────────────┐                      │
│  │ EMARegime(ema_span) → BULLISH / BEARISH       │                     │
│  │ AlwaysBullish() → for constant allocation     │                      │
│  │ (pluggable: momentum regime, vol regime, etc.)│                      │
│  └──────────────────────────────────────────────┘                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    OUTPUT LAYER                                         │
│                                                                         │
│  standardized.py                                                        │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ TRADE_LOG (one row per entry/exit event):                        │   │
│  │   date, ticker, trade_type, side, quantity,                      │   │
│  │   futures_price, [leg_0_strike, leg_0_premium, ...],             │   │
│  │   entry_date, holding_days, futures_pnl,                         │   │
│  │   leg_0_pnl, leg_1_pnl, gross_pnl, txn_cost, slippage,           │   │
│  │   net_pnl, return_pct, regime, reason                            │   │
│  │                                                                  │   │
│  │ DAILY_PNL (one row per trading day):                             │   │
│  │   date, cash, long_value, short_value,                           │   │
│  │   total_nav, daily_return, cumulative_return,                    │   │
│  │   drawdown, num_long, num_short, regime,                         │   │
│  │   long_alloc_pct, short_alloc_pct,                               │   │
│  │   unrealized_pnl, realized_pnl, total_pnl                        │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  performance.py                                                         │
│  ┌──────────────────────────────────────────────┐                       │
│  │ calc_cagr(), calc_mdd(), calc_sharpe(),      │                       │
│  │ calc_calmar(), calc_sortino(),               │                       │
│  │ regime_breakdown(), side_breakdown(),        │                       │
│  │ monthly_returns_table(), rolling_sharpe()    │                       │
│  └──────────────────────────────────────────────┘                       │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    PARAMETER SWEEP                                      │
│                                                                         │
│  parameter_sweep.py                                                     │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ generate_grid(param_dict) → List[ParamSet]                       │   │
│  │ run_sweep(engine_factory, grid) → consolidated_results.xlsx      │   │
│  │                                                                  │   │
│  │ Sweep dimensions include:                                        │   │
│  │   - allocations, stock counts, lookback, EMA span, rebal freq    │   │
│  │   - strategy legs (which combo of FUT/CE/PE)                     │   │
│  │   - expiry cycles: FUT[cm,nm,fm] × OPT[cw,nw,cm,nm,fm]           │   │
│  │   - cost/slippage models                                         │   │
│  │                                                                  │   │
│  │ parallel_run(n_workers) → optional multiprocessing               │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. The Instruments / Strategy Leg System (Core Design)


### 3.1 Leg Definition

```python
@dataclass
class Leg:
    instrument: str        # 'FUT', 'CE', 'PE', 'CASH'
    direction: int         # +1 (long) or -1 (short)
    otm_offset: float      # 0.0 for ATM/futures, 0.05 for 5% OTM, etc.
    expiry_cycle: str      # 'cm', 'nm', 'fm' for FUT; 'cw','nw','cm','nm','fm' for OPT
    strike_selection: str  # 'nearest', 'floor', 'ceil' (how to pick from chain)
```

### 3.2 Strategy as Leg Composition

```python
# Long collar (current code's long side)
LONG_COLLAR = Strategy(
    name="long_collar",
    legs=[
        Leg('FUT', +1, 0.0,  'auto'),          # Buy futures
        Leg('PE',  +1, 0.05, 'auto'),          # Buy 5% OTM put (protection)
        Leg('CE',  -1, 0.05, 'auto'),          # Sell 5% OTM call (income)
    ]
)

# Short collar (current code's short side)
SHORT_COLLAR = Strategy(
    name="short_collar",
    legs=[
        Leg('FUT', -1, 0.0,  'auto'),          # Sell futures
        Leg('CE',  +1, 0.05, 'auto'),          # Buy 5% OTM call (protection)
        Leg('PE',  -1, 0.05, 'auto'),          # Sell 5% OTM put (income)
    ]
)

# Naked futures (simple long/short)
NAKED_LONG = Strategy(name="naked_long", legs=[Leg('FUT', +1, 0.0, 'auto')])

# User shorthand: [+1, 0, +1, -1] → [FUT_long, skip_cash, PE_long, CE_short]
# Parsed by Strategy.from_vector([+1, 0, +1, -1], otm_offsets={'PE': 0.05, 'CE': 0.05})
```

### 3.3 Why `'auto'` for expiry_cycle?

The `contract_manager` resolves `'auto'` at runtime:
- For FUT: if days_to_cm_expiry ≤ rebalance_freq → nm, else cm.
- For OPT: same logic, but with weekly/monthly awareness.
- Can be overridden to a fixed cycle for sweep: `Leg('FUT', +1, 0.0, 'nm')`.

### 3.4 Unified PnL Calculation

Each `Leg` knows how to calculate its own PnL:

```python
# Pseudocode
class LegPosition:
    leg: Leg
    entry_price: float    # futures close or option premium
    strike: float         # NaN for futures
    
    def calc_pnl(self, exit_price, qty):
        """direction handles sign automatically"""
        return self.leg.direction * qty * (exit_price - self.entry_price)
```
---

## 4. Contract Manager — Expiry Cycle Resolution

```python
class ContractManager:
    def __init__(self, monthly_expiries, weekly_expiries, trading_dates):
        ...
    
    def resolve_cycle(self, date, rebal_freq, kind='monthly'):
        """
        For FUT: cm / nm / fm
        For OPT: cw / nw / cm / nm / fm
        
        Logic: If current-cycle expiry is within rebal_freq trading days,
               step to next cycle.
        """
    
    def get_expiry_date(self, date, cycle, kind='monthly'):
        """Return the actual expiry date for a given cycle label."""
    
    def rollover_positions(self, portfolio, date):
        """After a monthly expiry crossing, relabel nm→cm, fm→nm."""
    
    def fallback_chain(self, cycle):
        """If data missing for 'cm', try 'nm'. Ordered fallback."""
        return {'cm': ['cm','nm'], 'nm': ['nm','fm'], ...}
```

## 5. Signal Module Design

### 5.1 Abstract Interface

```python
class BaseSignal(ABC):
    @abstractmethod
    def generate(self, date, universe, price_data) -> pd.DataFrame:
        """
        Returns DataFrame with columns:
          date, ticker, direction (+1/-1), signal (float), weight (float)
        
        `direction` is determined by ranking:
          top N → direction = +1 (long candidates)
          bottom N → direction = -1 (short candidates)
        """
```

### 5.2 Weighting

```python
class EqualWeight:
    def apply(self, signal_df, n_long, n_short):
        # weight = 1/n for each side
        
class SignalWeight:
    def apply(self, signal_df, n_long, n_short):
        # weight ∝ abs(signal) within each side, normalized to sum=1
```

### 5.3 Signal DataFrame Schema

```
| date       | ticker | direction | signal  | weight |
|------------|--------|-----------|---------|--------|
| 2024-01-02 | INFY   | +1        | 0.342   | 0.200  |
| 2024-01-02 | TCS    | +1        | 0.287   | 0.200  |
| 2024-01-02 | SBIN   | -1        | -0.156  | 0.200  |
| 2024-01-02 | HDFC   | -1        | -0.203  | 0.200  |
```

---

## 6. Execution / Costs / Slippage Module

### 6.1 Transaction Costs

```python
class BaseCostModel(ABC):
    @abstractmethod
    def calculate(self, price, quantity, instrument_type) -> float:
        """Returns total cost in ₹"""

class FlatBPS(BaseCostModel):
    def __init__(self, bps):
        self.bps = bps
    def calculate(self, price, quantity, instrument_type):
        return quantity * price * (self.bps / 10_000)

class TieredBPS(BaseCostModel):
    """Different bps for FUT vs OPT vs CASH"""
    ...
```

### 6.2 Slippage

```python
class BaseSlippage(ABC):
    @abstractmethod
    def adjust_price(self, price, direction, instrument_type) -> float:
        """Returns effective execution price"""

class FixedPctSlippage(BaseSlippage):
    def __init__(self, pct=0.001):  # 10 bps
        self.pct = pct
    def adjust_price(self, price, direction, instrument_type):
        # Buying → price goes up, Selling → price goes down
        return price * (1 + direction * self.pct)
```

### 6.3 These are injected into the engine

The engine calls `cost_model.calculate()` and `slippage.adjust_price()` at every entry/exit point. Clean separation — swap models without touching engine code.

---

## 7. Standardized Output Schema

### 7.1 Trade Log

Every entry, exit, re-entry, and corporate action event produces exactly one row:

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Event date |
| `ticker` | str | Instrument |
| `trade_type` | str | LONG_ENTRY, LONG_EXIT, SHORT_ENTRY, SHORT_EXIT, LONG_REENTRY, SHORT_REENTRY, DIVIDEND_INCOME |
| `side` | str | long / short |
| `quantity` | int | Lot size |
| `futures_price` | float | Futures price at execution |
| `leg_details` | list[dict] | Per-leg: {type, strike, entry_premium, exit_premium, pnl} |
| `entry_date` | datetime | Original entry date |
| `holding_days` | int | Calendar days held |
| `futures_pnl` | float | Futures-only P&L |
| `options_pnl` | float | Sum of all option legs P&L |
| `gross_pnl` | float | futures_pnl + options_pnl |
| `txn_cost` | float | Transaction costs |
| `slippage_cost` | float | Slippage costs |
| `net_pnl` | float | gross - txn - slippage |
| `return_pct` | float | net_pnl / entry_value × 100 |
| `regime` | str | BULLISH / BEARISH |
| `reason` | str | REBALANCE, EXPIRY, LARGE_DIV, BONUS, SPLIT |
| `contract_cycle` | str | cm / nm / fm |

### 7.2 Daily PnL

One row per trading day:

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Trading date |
| `cash` | float | Cash balance |
| `long_gross_value` | float | Sum of long position market values |
| `short_gross_value` | float | Sum of short position market values |
| `total_nav` | float | Cash + positions + unrealized |
| `daily_return` | float | NAV pct change |
| `cumulative_return` | float | Since inception |
| `drawdown` | float | From peak |
| `num_long` | int | Active long positions |
| `num_short` | int | Active short positions |
| `regime` | str | Current regime |
| `unrealized_pnl` | float | Mark-to-market |
| `realized_pnl_today` | float | Today's realized |
| `cumulative_realized` | float | Running total |

### 7.3 Metrics Calculated From These

```
CAGR = (final_nav / initial_nav)^(252/trading_days) - 1
MDD  = min(drawdown column)
Sharpe = mean(daily_return) / std(daily_return) × √252
Calmar = CAGR / abs(MDD)
Sortino = CAGR / downside_deviation
```

---
