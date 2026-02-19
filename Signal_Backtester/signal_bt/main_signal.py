"""
Signal-based backtester — entry point.

Shows three usage modes:
  A. Load signals from CSV
  B. Generate signals internally (EMA rider)
  C. Parameter sweep
"""

import datetime as dt_module
import pandas as pd

from backtest.signal_bt.config import (
    SignalBacktestConfig,
    SignalStrategyParams,
    DEFAULT_SIGNAL_GRID,
)
from backtest.signal_bt.signal_loader import SignalLoader
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.engine import SignalEngine
from backtest.signal_bt.output import (
    save_signal_run_results,
    save_signal_consolidated_results,
)
from backtest.signal_bt.corp_actions import load_corporate_actions
from backtest.execution.costs import FlatBPS, ZeroCost
from backtest.sweep.parameter_sweep import generate_param_grid, run_sweep


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

cfg = SignalBacktestConfig(
    start_date="2025-01-01",
    end_date="2025-01-10",
    initial_capital=10_000_000,
    bar_interval="1m",
    execution_delay_minutes=2,
    default_expiry="cm",
    default_otm_pct=0.05,
    fut_roll_enabled=False,
    fut_roll_ttm_days=3,
    include_greeks=True,
    asset_type="index",
    handle_corp_actions=False,
    results_dir=r"signal-bt-results",
)


# ═══════════════════════════════════════════════════════════════════════════
# OPTION A: Load signals from CSV
# ═══════════════════════════════════════════════════════════════════════════

def run_from_csv():
    params = SignalStrategyParams(
        signal_source="csv",
        signal_csv_path=r"test_comprehensive.csv",
        transaction_cost_bps=7.0,
    )

    loader = SignalLoader(cfg)
    signals = loader.load_csv(params.signal_csv_path)
    signals = loader.apply_execution_delay(signals, cfg.execution_delay_minutes)
    print(f"Loaded {len(signals)} signal rows")

    # Print signal sheet for verification
    print("\nSignal sheet after delay:")
    print(signals[["execution_time", "ticker", "entry_long", "exit_long",
                    "entry_short", "exit_short", "instrument", "expiry",
                    "weight", "strike"]].to_string(index=False))
    print()

    data = SignalDataFetcher(cfg)
    cost_model = FlatBPS(params.transaction_cost_bps)

    engine = SignalEngine(
        cfg=cfg, params=params, signals_df=signals,
        data_fetcher=data, cost_model=cost_model,
    )
    results = engine.run()

    cfg.ensure_dirs()
    save_signal_run_results(results, cfg.results_dir)

    # Print trade log
    df_trades = results["df_trades"]
    if not df_trades.empty:
        print("\n=== TRADE LOG ===")
        key_cols = [c for c in ["trade_id", "ticker", "trade_type", "quantity",
                                "gross_pnl", "txn_cost", "net_pnl", "reason"]
                    if c in df_trades.columns]
        print(df_trades[key_cols].to_string(index=False))

    # Print daily PnL
    df_daily = results["df_daily_pnl"]
    if not df_daily.empty:
        print("\n=== DAILY PnL ===")
        print(df_daily.to_string(index=False))

    # Print MBM summary
    df_mbm = results.get("df_mbm_pnl", pd.DataFrame())
    if not df_mbm.empty:
        print(f"\n=== MBM PnL: {len(df_mbm)} rows ===")
        print(df_mbm[["timestamp", "total_value", "unrealised_pnl",
                       "num_open_trades"]].head(10).to_string(index=False))
        print("...")
        print(df_mbm[["timestamp", "total_value", "unrealised_pnl",
                       "num_open_trades"]].tail(5).to_string(index=False))

    print(f"\nResults saved to {cfg.results_dir}/{params.run_name}/")



# ═══════════════════════════════════════════════════════════════════════════
# OPTION B: Generate signals internally (build your own)
# ═══════════════════════════════════════════════════════════════════════════

def generate_ema_signals(
    ticker: str = "NIFTY",
    ema_span: int = 20,
    timeframe: str = "1h",
    start_date: str = "2016-01-01",
    end_date: str = "2025-03-28",
) -> pd.DataFrame:
    """
    EMA rider signal generator — produces a signal sheet.

    This is a template. Replace the logic with your own strategy.
    The output must be a DataFrame matching the signal sheet schema.
    """
    from marketdata import Index

    idx = Index()

    # Fetch price bars (chunked by year)
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    dfs = []
    current = start
    while current < end:
        chunk_end = min(current + pd.DateOffset(years=1) - pd.Timedelta(days=1), end)
        df = idx.get_prices(
            f"{ticker} 50" if ticker == "NIFTY" else ticker,
            current.strftime("%Y-%m-%d"),
            chunk_end.strftime("%Y-%m-%d"),
            interval=timeframe,
            columns="ohlc",
        )
        if df is not None and len(df) > 0:
            dfs.append(df)
        current = chunk_end + pd.Timedelta(days=1)

    if not dfs:
        return pd.DataFrame()

    bars = pd.concat(dfs, ignore_index=True)
    bars = bars.sort_values("timestamp").reset_index(drop=True)
    bars["EMA"] = bars["close"].ewm(span=ema_span, adjust=False).mean()

    # ── Signal generation (simplified EMA crossover) ──────────────────
    signals = []
    position = 0  # 0 = flat, +1 = long, -1 = short

    for _, row in bars.iterrows():
        ts = row["timestamp"]

        if position == 0:
            if row["close"] > row["EMA"]:
                signals.append({
                    "timestamp": ts, "ticker": ticker,
                    "entry_long": 1, "exit_long": 0,
                    "entry_short": 0, "exit_short": 0,
                    "instrument": "FUT", "weight": 1.0,
                })
                position = +1
            elif row["close"] < row["EMA"]:
                signals.append({
                    "timestamp": ts, "ticker": ticker,
                    "entry_long": 0, "exit_long": 0,
                    "entry_short": 1, "exit_short": 0,
                    "instrument": "FUT", "weight": 1.0,
                })
                position = -1

        elif position == +1 and row["close"] < row["EMA"]:
            # Exit long + enter short
            signals.append({
                "timestamp": ts, "ticker": ticker,
                "entry_long": 0, "exit_long": 1,
                "entry_short": 0, "exit_short": 0,
                "instrument": "FUT", "weight": 1.0,
            })
            signals.append({
                "timestamp": ts, "ticker": ticker,
                "entry_long": 0, "exit_long": 0,
                "entry_short": 1, "exit_short": 0,
                "instrument": "FUT", "weight": 1.0,
            })
            position = -1

        elif position == -1 and row["close"] > row["EMA"]:
            # Exit short + enter long
            signals.append({
                "timestamp": ts, "ticker": ticker,
                "entry_long": 0, "exit_long": 0,
                "entry_short": 0, "exit_short": 1,
                "instrument": "FUT", "weight": 1.0,
            })
            signals.append({
                "timestamp": ts, "ticker": ticker,
                "entry_long": 1, "exit_long": 0,
                "entry_short": 0, "exit_short": 0,
                "instrument": "FUT", "weight": 1.0,
            })
            position = +1

    return pd.DataFrame(signals)


def run_internal_signals():
    """Run backtest with internally generated signals."""

    params = SignalStrategyParams(
        signal_source="internal",
        ema_span=20,
        signal_timeframe="1h",
        transaction_cost_bps=7.0,
    )

    # Generate signals
    signals_raw = generate_ema_signals(
        ticker="NIFTY",
        ema_span=params.ema_span,
        timeframe=params.signal_timeframe,
        start_date=cfg.start_date,
        end_date=cfg.end_date,
    )
    print(f"Generated {len(signals_raw)} signal rows")

    # Validate + apply delay
    loader = SignalLoader(cfg)
    signals = loader.from_dataframe(signals_raw)
    signals = loader.apply_execution_delay(signals, cfg.execution_delay_minutes)

    # Data + engine
    data = SignalDataFetcher(cfg)
    cost_model = FlatBPS(params.transaction_cost_bps)

    engine = SignalEngine(
        cfg=cfg,
        params=params,
        signals_df=signals,
        data_fetcher=data,
        cost_model=cost_model,
    )
    results = engine.run()

    # Save
    cfg.ensure_dirs()
    save_signal_run_results(results, cfg.results_dir)
    print(f"\nResults saved to {cfg.results_dir}/{params.run_name}/")


# ═══════════════════════════════════════════════════════════════════════════
# OPTION C: Parameter sweep
# ═══════════════════════════════════════════════════════════════════════════

def run_sweep_mode():
    """Sweep over signal parameters (EMA span, timeframe, costs)."""

    grid = {
        "ema_span": [20, 50, 100],
        "signal_timeframe": ["1h"],
        "transaction_cost_bps": [7.0],
        "signal_source": ["internal"],
    }
    params_list = generate_param_grid(grid)
    print(f"Sweep: {len(params_list)} parameter combinations")

    def engine_factory(params, run_id):
        # Generate signals for this param set
        signals_raw = generate_ema_signals(
            ticker="NIFTY",
            ema_span=params.ema_span,
            timeframe=params.signal_timeframe,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
        )
        loader = SignalLoader(cfg)
        signals = loader.from_dataframe(signals_raw)
        signals = loader.apply_execution_delay(signals, cfg.execution_delay_minutes)

        data = SignalDataFetcher(cfg)
        cost_model = FlatBPS(params.transaction_cost_bps)

        engine = SignalEngine(
            cfg=cfg,
            params=params,
            signals_df=signals,
            data_fetcher=data,
            cost_model=cost_model,
        )
        results = engine.run()

        # Save individual run
        save_signal_run_results(results, cfg.results_dir)
        return results

    all_results = run_sweep(params_list, engine_factory)

    # Consolidated summary
    cfg.ensure_dirs()
    df_summary = save_signal_consolidated_results(all_results, cfg.results_dir)
    print("\nTop results:")
    print(
        df_summary[
            ["run_name", "sharpe_ratio", "total_return", "max_drawdown",
             "n_long_trades", "n_short_trades"]
        ].head(10).to_string(index=False)
    )


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Uncomment the mode you want:

    run_from_csv()
    # run_internal_signals()
    # run_sweep_mode()
