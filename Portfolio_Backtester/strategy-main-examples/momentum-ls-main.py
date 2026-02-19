"""
Entry point for the modular backtesting engine.

Wires together:
    config → data → signals → instruments → engine → sweep → output

Usage:
    python -m backtest.{main}
"""

from __future__ import annotations

import warnings
import pandas as pd
import datetime as dt_module

from backtest.config import BacktestConfig, StrategyParams, DEFAULT_PARAMETER_GRID
from backtest.data.data_loader import DataStore
from backtest.data.corp_actions import load_corporate_actions
from backtest.data.fno_fetcher import FnOFetcher
# from backtest.data.cash_fetcher import CashFetcher
from backtest.signals.momentum import MomentumSignal

from backtest.instruments.strategy import LONG_COLLAR, SHORT_COLLAR, NAKED_LONG, NAKED_SHORT

from backtest.engine.backtest import BacktestEngine
from backtest.output.standardized import save_run_results, save_consolidated_results
from backtest.sweep.parameter_sweep import generate_param_grid, run_sweep

warnings.filterwarnings("ignore")

def main() -> None:
    # ═══════════════════════════════════════════════════════════════════
    # 1. CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════
    cfg = BacktestConfig()
    cfg.ensure_dirs()

    # ═══════════════════════════════════════════════════════════════════
    # 2. LOAD ALL DATA (once, shared across sweep runs)
    # ═══════════════════════════════════════════════════════════════════
    data = DataStore(cfg).load()

    corp_actions_df = load_corporate_actions(
        cfg, data.get_trading_dates_series()
    )

    fno_fetcher = FnOFetcher(cfg)
    # cash_fetcher = CashFetcher(cfg, data.price_pivot)

    # ═══════════════════════════════════════════════════════════════════
    # 3. PARAMETER GRID
    # ═══════════════════════════════════════════════════════════════════
    params_list = generate_param_grid(DEFAULT_PARAMETER_GRID)

    # for p in params_list:
    #     p.rebalance_mode = "custom"
    #     p.custom_rebalance_dates = ["2025-01-15", "2025-02-03", "2025-02-28"]

    print(f"\nParameter sweep: {len(params_list)} combinations\n")

    # ═══════════════════════════════════════════════════════════════════
    # 4. ENGINE FACTORY
    # ═══════════════════════════════════════════════════════════════════
    def engine_factory(params: StrategyParams, run_id: int) -> dict:
        """Construct, run, and save results for one parameter set."""
        print(f"\n--- Run {run_id}: {params.run_name} ---")

    # ═══════════════════════════════════════════════════════════════════
    # 5. SIGNAL
    # ══════════════════════════════════════════════════════════════════
        signal_gen = MomentumSignal(
            df_cash=data.df_cash,
            nifty_constituents=data.nifty_constituents,
            lookback=params.lookback,
        )

    # ═══════════════════════════════════════════════════════════════════
    # 6. BUILD ENGINE 
    # ═══════════════════════════════════════════════════════════════════
        engine = BacktestEngine(
            cfg=cfg,
            params=params,
            data=data,
            signal_gen=signal_gen,
            fno_fetcher=fno_fetcher,
            # cash_fetcher=cash_fetcher,
            corp_actions_df=corp_actions_df,
            long_strategy=LONG_COLLAR,
            short_strategy=SHORT_COLLAR,
        )

        results = engine.run()

        # Patch in transaction costs from portfolio
        results["total_transaction_costs"] = engine.portfolio.total_transaction_costs

        # Save per-run CSVs
        save_run_results(results, cfg.results_dir)

        return results

    # ═══════════════════════════════════════════════════════════════════
    # 5. RUN SWEEP
    # ═══════════════════════════════════════════════════════════════════
    all_results = run_sweep(params_list, engine_factory)

    # ═══════════════════════════════════════════════════════════════════
    # 6. CONSOLIDATED OUTPUT
    # ═══════════════════════════════════════════════════════════════════
    if all_results:
        df_summary = save_consolidated_results(all_results, cfg.results_dir)
        print(f"\nDone! {len(all_results)} runs.")
        print(
            df_summary[
                ["run_name", "annualized_return", "sharpe_ratio", "max_drawdown"]
            ]
            .head(10)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
