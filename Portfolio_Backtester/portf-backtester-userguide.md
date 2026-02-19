# Strategy Guide

## How It Works

Every backtest needs **two strategies** — one for longs, one for shorts. A strategy is a list of instruments ("legs") that are traded together as one position.

---

## The Four Instruments

| Code   | What It Is     | `+1` means     | `-1` means      |
|--------|----------------|----------------|-----------------|
| `FUT`  | Stock futures  | Buy futures    | Short futures   |
| `CASH` | Equity stock   | Buy delivery   | Short-sell      |
| `PE`   | Put option     | Buy put        | Sell put        |
| `CE`   | Call option    | Buy call       | Sell call       |

---

## How to run?

Main files are the entry point to the backtester. A few examples (inside \strategy-main-examples) have been provided. Duplicate & edit the file as per your use case and then drag it out to the parent folder. Then, run the following command:

python main-file-name.py

## Pre-Built Strategies

Import and use directly:

```python
from backtest.instruments.strategy import (
    LONG_COLLAR, SHORT_COLLAR,                  # FUT + PE + CE
    NAKED_LONG, NAKED_SHORT,                    # FUT only
    CASH_LONG, CASH_SHORT,                      # Equity only
    CASH_COLLAR_LONG, CASH_COLLAR_SHORT,        # Equity + PE + CE
)
```

| Name               | Legs                                    | Needs `cash_fetcher`? |
|--------------------|-----------------------------------------|:---------------------:|
| `LONG_COLLAR`      | Buy FUT + Buy 5% PE + Sell 5% CE       | No                    |
| `SHORT_COLLAR`     | Sell FUT + Buy 5% CE + Sell 5% PE      | No                    |
| `NAKED_LONG`       | Buy FUT                                | No                    |
| `NAKED_SHORT`      | Sell FUT                               | No                    |
| `CASH_LONG`        | Buy equity                             | Yes                   |
| `CASH_SHORT`       | Short equity                           | Yes                   |
| `CASH_COLLAR_LONG` | Buy equity + Buy 5% PE + Sell 5% CE   | Yes                   |
| `CASH_COLLAR_SHORT`| Short equity + Buy 5% CE + Sell 5% PE | Yes                   |

---

## Custom Strategies

Use a 4-element vector: **`[FUT, CASH, PE, CE]`** — `+1` = buy, `-1` = sell, `0` = skip.

```python
from backtest.instruments.strategy import Strategy

# Futures + protective put only
my_strat = Strategy.from_vector([+1, 0, +1, 0], name="fut_with_put")

# Short equity + buy protective call
my_strat = Strategy.from_vector([0, -1, 0, +1], name="short_protected")

# Custom OTM offsets (3% put, 8% call)
my_strat = Strategy.from_vector([+1, 0, +1, -1], name="custom_collar",
                                 otm_offsets={"PE": 0.03, "CE": 0.08})
```

---

## Plugging Into main.py

Three things to change:

**1. Choose strategies** (in `engine_factory`):
```python
long_strategy=LONG_COLLAR,       # ← swap this
short_strategy=SHORT_COLLAR,     # ← swap this
```

**2. If using CASH legs**, uncomment cash_fetcher:
```python
cash_fetcher = CashFetcher(cfg, data.price_pivot)   # in data loading
cash_fetcher=cash_fetcher,                           # in engine constructor
```

**3. Set parameters**:
```python
# Single run:
params_list = [StrategyParams(top_long_stocks=5, top_short_stocks=5, rebalance_freq=5)]

# Or sweep:
params_list = generate_param_grid({
    "top_short_stocks": [5, 10],
    "rebalance_freq":   [3, 5, 7, 10],
    # ... single-value keys for everything else
})
```

---

## Custom Rebalance Dates

```python
params = StrategyParams(
    rebalance_mode="custom",
    custom_rebalance_dates=["2025-01-29", "2025-02-27", "2025-03-27"],
)
```

---

## Trade Execution Times

```python
import datetime as dt_module

cfg = BacktestConfig(
    trade_time_entry=dt_module.time(9, 29, 59),    # enter at 9:30
    trade_time_exit=dt_module.time(14, 59, 59),     # exit at 3:00
    trade_time_mtm=dt_module.time(15, 14, 59),      # mark at 3:15
)
```

---

## Quick Reference

| I want to...                    | Where                                              |
|---------------------------------|----------------------------------------------------|
| Use a different strategy        | `main.py` → change `long_strategy` / `short_strategy` |
| Create a custom strategy        | `main.py` → `Strategy.from_vector(...)` inline     |
| Change dates / capital / times  | `main.py` → `BacktestConfig(...)` args             |
| Change allocations / lookback   | `main.py` → `StrategyParams(...)` args             |
| Run a parameter sweep           | `main.py` → define grid dict                       |
| Use custom rebalance dates      | `main.py` → `rebalance_mode="custom"` in params    |
| Add a new signal type           | `signals/` → subclass `BaseSignal`                 |
| Save a reusable preset strategy | `instruments/strategy.py` → add at bottom          |
