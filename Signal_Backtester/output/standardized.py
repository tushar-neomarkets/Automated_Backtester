"""
Standardised output writers.

Saves:
  • Per-run: ``daily_pnl.csv`` and ``trade_log.csv``
  • Consolidated sweep: ``consolidated_results.xlsx``
"""

from __future__ import annotations

import os
from typing import Dict, Any, List

import pandas as pd


def save_run_results(
    results: Dict[str, Any],
    results_dir: str,
) -> None:
    """
    Save daily PnL and trade log CSVs for a single run.

    Creates a sub-folder named after the run inside *results_dir*.
    """
    run_name = results["run_name"]
    run_dir = os.path.join(results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    df_daily: pd.DataFrame = results["df_daily_pnl"]
    df_trades: pd.DataFrame = results["df_trades"]

    df_daily.to_csv(os.path.join(run_dir, "daily_pnl.csv"), index=False)
    df_trades.to_csv(os.path.join(run_dir, "trade_log.csv"), index=False)


def save_consolidated_results(
    all_results: List[Dict[str, Any]],
    results_dir: str,
) -> pd.DataFrame:
    """
    Flatten sweep results into a summary DataFrame and save to Excel.

    Returns the sorted DataFrame.
    """
    rows = []
    for r in all_results:
        params = r["params"]
        rows.append({
            "run_name": r["run_name"],
            "bullish_long_allocation": params.bullish_long_allocation,
            "bullish_short_allocation": params.bullish_short_allocation,
            "bearish_long_allocation": params.bearish_long_allocation,
            "bearish_short_allocation": params.bearish_short_allocation,
            "top_long_stocks": params.top_long_stocks,
            "top_short_stocks": params.top_short_stocks,
            "lookback": params.lookback,
            "ema_span": params.ema_span,
            "rebalance_freq": params.rebalance_freq,
            "total_return": r.get("total_return", 0),
            "annualized_return": r.get("annualized_return", 0),
            "sharpe_ratio": r.get("sharpe_ratio", 0),
            "max_drawdown": r.get("max_drawdown", 0),
            "calmar_ratio": r.get("calmar_ratio", 0),
            "annual_volatility": r.get("annual_volatility", 0),
            "final_value": r.get("final_value", 0),
            "total_transaction_costs": r.get("total_transaction_costs", 0),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("sharpe_ratio", ascending=False)
    df.to_excel(
        os.path.join(results_dir, "consolidated_results.xlsx"), index=False
    )
    return df
