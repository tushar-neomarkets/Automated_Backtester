"""
Test script: Cash instrument validation.

Runs a simple CASH_SHORT strategy (short-sell equity) with a single
parameter set to verify the cash data pipeline works end-to-end.

Usage:
    python -m backtest.main-cash
"""

from __future__ import annotations

import warnings
import pandas as pd
import datetime as dt_module

from backtest.config import BacktestConfig, StrategyParams
from backtest.data.data_loader import DataStore
from backtest.data.corp_actions import load_corporate_actions
from backtest.data.fno_fetcher import FnOFetcher
from backtest.data.cash_fetcher import CashFetcher
from backtest.signals.momentum import MomentumSignal
from backtest.instruments.strategy import CASH_LONG, CASH_SHORT
from backtest.engine.backtest import BacktestEngine
from backtest.output.standardized import save_run_results

warnings.filterwarnings("ignore")


def main() -> None:
    # ═══════════════════════════════════════════════════════════════════
    # 1. CONFIG — short date range for quick testing
    # ═══════════════════════════════════════════════════════════════════
    cfg = BacktestConfig(
        start_date="2025-01-01",
        end_date="2025-01-28",
        initial_capital=10_000_000,
        trade_time_entry = dt_module.time(9, 29, 59),
        trade_time_exit  = dt_module.time(14, 29, 59),
    )
    cfg.ensure_dirs()

    # ═══════════════════════════════════════════════════════════════════
    # 2. SINGLE PARAM SET — no sweep, just one run
    # ═══════════════════════════════════════════════════════════════════
    params = StrategyParams(
        bullish_long_allocation=0.0,
        bullish_short_allocation=1.0,
        bearish_long_allocation=0.0,
        bearish_short_allocation=1.0,
        top_long_stocks=0,
        top_short_stocks=5,
        lookback=21,
        ema_span=21,
        rebalance_freq=5,
        transaction_cost_bps=0,
        weight_scheme="equal",
    )

    # ═══════════════════════════════════════════════════════════════════
    # 3. LOAD DATA
    # ═══════════════════════════════════════════════════════════════════
    data = DataStore(cfg).load()

    corp_actions_df = load_corporate_actions(
        cfg, data.get_trading_dates_series()
    )

    # FnO fetcher still needed — CASH_SHORT has no FnO legs,
    # but the engine constructor requires it. It won't be called.
    fno_fetcher = FnOFetcher(cfg)

    # Cash fetcher — THIS IS THE NEW PIECE
    cash_fetcher = CashFetcher(cfg, data.price_pivot)

    # ═══════════════════════════════════════════════════════════════════
    # 4. SIGNAL
    # ═══════════════════════════════════════════════════════════════════
    signal_gen = MomentumSignal(
        df_cash=data.df_cash,
        nifty_constituents=data.nifty_constituents,
        lookback=params.lookback,
    )

    # ═══════════════════════════════════════════════════════════════════
    # 5. BUILD ENGINE — cash-only short strategy
    #
    #    CASH_SHORT = Strategy(name="cash_short", legs=[Leg("CASH", -1, 0.0)])
    #
    #    This means: short-sell equity, no options, no futures.
    #    The engine will:
    #      - Skip FnO fetches entirely (strategy.needs_fno_data = False)
    #      - Fetch 1m cash bars via CashFetcher at trade_time_entry
    #      - Size position: qty = allocation / cash_price
    #      - MTM daily via CashFetcher at trade_time_mtm
    #      - Corp actions: dividends credited (CASH leg receives divs)
    # ═══════════════════════════════════════════════════════════════════
    engine = BacktestEngine(
        cfg=cfg,
        params=params,
        data=data,
        signal_gen=signal_gen,
        fno_fetcher=fno_fetcher,
        corp_actions_df=corp_actions_df,
        cash_fetcher=cash_fetcher,          # ← pass it in
        long_strategy=CASH_LONG,            # won't be used (0% long alloc)
        short_strategy=CASH_SHORT,          # short-sell equity
    )

    # ═══════════════════════════════════════════════════════════════════
    # 6. RUN
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n--- Test Run: {params.run_name} ---")
    print(f"    Long strategy:  {engine.long_strategy.name} (legs: {[l.instrument for l in engine.long_strategy.legs]})")
    print(f"    Short strategy: {engine.short_strategy.name} (legs: {[l.instrument for l in engine.short_strategy.legs]})")
    print(f"    needs_fno={engine._needs_fno}, needs_cash={engine._needs_cash}")
    print(f"    Cash interval: {cfg.cash_interval}")
    print()

    results = engine.run()

    # ═══════════════════════════════════════════════════════════════════
    # 7. PRINT RESULTS
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"CASH SHORT TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Total Return:     {results.get('total_return', 0):.2f}%")
    print(f"  Annualized Return:{results.get('annualized_return', 0):.2f}%")
    print(f"  Sharpe Ratio:     {results.get('sharpe_ratio', 0):.3f}")
    print(f"  Max Drawdown:     {results.get('max_drawdown', 0):.2f}%")
    print(f"  Final Value:      ₹{results.get('final_value', 0):,.2f}")
    print(f"{'='*60}")

    # Quick check on trade log
    df_trades = results.get("df_trades", pd.DataFrame())
    if not df_trades.empty:
        print(f"\n  Trade log: {len(df_trades)} entries")
        print(f"  Columns: {list(df_trades.columns)}")
        print(f"\n  First 5 trades:")
        cols = ["date", "trade_type", "ticker", "quantity",
                "cash_entry_price", "net_pnl", "regime"]
        show_cols = [c for c in cols if c in df_trades.columns]
        print(df_trades[show_cols].head().to_string(index=False))
    else:
        print("\n  WARNING: Trade log is empty!")

    # Quick check on daily PnL
    df_daily = results.get("df_daily_pnl", pd.DataFrame())
    if not df_daily.empty:
        print(f"\n  Daily PnL: {len(df_daily)} rows")
        print(f"  NAV range: ₹{df_daily['total_value'].min():,.0f} → ₹{df_daily['total_value'].max():,.0f}")
        print(f"  First day: {df_daily.iloc[0]['date'].date()}, NAV: ₹{df_daily.iloc[0]['total_value']:,.0f}")
        print(f"  Last day:  {df_daily.iloc[-1]['date'].date()}, NAV: ₹{df_daily.iloc[-1]['total_value']:,.0f}")

    # Save
    save_run_results(results, cfg.results_dir)
    print(f"\n  Results saved to {cfg.results_dir}/{params.run_name}/")


if __name__ == "__main__":
    main()