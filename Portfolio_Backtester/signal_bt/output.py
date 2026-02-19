"""
Standardised output writers for the signal-based backtester.

Mirrors ``output/standardized.py`` from the portfolio backtester.

Saves:
  • Per-run: ``trade_log.csv``, ``daily_pnl.csv``, ``roll_log.csv``
  • Consolidated sweep: ``consolidated_results.xlsx``
"""

from __future__ import annotations

import os
from typing import Dict, Any, List

import pandas as pd


def save_signal_run_results(
    results: Dict[str, Any],
    results_dir: str,
) -> None:
    """
    Save all CSVs for a single run.

    Creates a sub-folder named after the run inside *results_dir*.
    Mirrors ``save_run_results`` from the portfolio backtester.
    """
    run_name = results["run_name"]
    run_dir = os.path.join(results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Daily PnL
    df_daily: pd.DataFrame = results["df_daily_pnl"]
    df_daily.to_csv(os.path.join(run_dir, "daily_pnl.csv"), index=False)

    # Trade log
    df_trades: pd.DataFrame = results["df_trades"]
    df_trades.to_csv(os.path.join(run_dir, "trade_log.csv"), index=False)

    # Roll log
    df_rolls: pd.DataFrame = results.get("df_rolls", pd.DataFrame())
    if not df_rolls.empty:
        df_rolls.to_csv(os.path.join(run_dir, "roll_log.csv"), index=False)

    # Corp action log
    df_corp: pd.DataFrame = results.get("df_corp_actions", pd.DataFrame())
    if not df_corp.empty:
        df_corp.to_csv(os.path.join(run_dir, "corp_action_log.csv"), index=False)


def save_signal_consolidated_results(
    all_results: List[Dict[str, Any]],
    results_dir: str,
) -> pd.DataFrame:
    """
    Flatten sweep results into a summary DataFrame and save to Excel.

    Mirrors ``save_consolidated_results`` from the portfolio backtester.
    Returns the sorted DataFrame.
    """
    rows = []
    for r in all_results:
        params = r["params"]
        rows.append({
            "run_name": r["run_name"],
            "signal_source": params.signal_source,
            "ema_span": params.ema_span,
            "signal_timeframe": params.signal_timeframe,
            "transaction_cost_bps": params.transaction_cost_bps,
            "hedge_enabled": params.hedge_enabled,
            "hedge_otm_pct": params.hedge_otm_pct,
            "hedge_expiry": params.hedge_expiry,
            "total_return": r.get("total_return", 0),
            "annualized_return": r.get("annualized_return", 0),
            "sharpe_ratio": r.get("sharpe_ratio", 0),
            "max_drawdown": r.get("max_drawdown", 0),
            "calmar_ratio": r.get("calmar_ratio", 0),
            "annual_volatility": r.get("annual_volatility", 0),
            "final_value": r.get("final_value", 0),
            "overall_win_rate": r.get("overall_win_rate", 0),
            "n_long_trades": r.get("n_long_trades", 0),
            "n_short_trades": r.get("n_short_trades", 0),
            "avg_pnl_per_trade": r.get("avg_pnl_per_trade", 0),
            "median_holding_days": r.get("median_holding_days", 0),
            "total_transaction_costs": r.get("total_transaction_costs", 0),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("sharpe_ratio", ascending=False)

    os.makedirs(results_dir, exist_ok=True)
    df.to_excel(
        os.path.join(results_dir, "consolidated_results.xlsx"), index=False,
    )
    return df
