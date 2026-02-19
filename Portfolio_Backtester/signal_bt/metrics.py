"""
Performance metrics for the signal-based backtester.

Mirrors ``metrics/performance.py`` from the portfolio backtester with
additional per-trade statistics:
  • Average P&L per trade
  • Median holding time
  • Win rate by direction
  • Rolling P&L impact
  • Hedge cost summary (if hedges present)
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd


def compute_signal_metrics(
    df_daily: pd.DataFrame,
    df_trades: pd.DataFrame,
    initial_capital: float,
) -> Dict[str, Any]:
    """
    Compute all performance metrics.

    Parameters
    ----------
    df_daily        : daily PnL DataFrame (must have ``total_value``)
    df_trades       : trade log DataFrame
    initial_capital : starting capital (₹)

    Returns
    -------
    dict of metric name → value
    """
    if df_daily.empty:
        return _empty_metrics()

    # ── Daily returns & drawdown ────────────────────────────────────────
    df_daily = df_daily.copy()
    df_daily["daily_return"] = df_daily["total_value"].pct_change()
    df_daily["cumulative_return"] = (
        df_daily["total_value"] / initial_capital - 1
    ) * 100
    df_daily["drawdown"] = (
        df_daily["total_value"] / df_daily["total_value"].cummax() - 1
    ) * 100

    # ── Headline numbers ────────────────────────────────────────────────
    final_value = df_daily["total_value"].iloc[-1]
    total_return = (final_value / initial_capital - 1) * 100
    days = len(df_daily)
    years = days / 252

    ann_return = (
        ((1 + total_return / 100) ** (1 / years) - 1) * 100
        if years > 0 else 0.0
    )
    ann_vol = df_daily["daily_return"].std() * np.sqrt(252) * 100
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    max_dd = df_daily["drawdown"].min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    # ── Trade-level stats ───────────────────────────────────────────────
    exit_mask = (
        df_trades["trade_type"].str.contains("EXIT")
        if not df_trades.empty and "trade_type" in df_trades.columns
        else pd.Series(dtype=bool)
    )
    all_exits = df_trades[exit_mask] if exit_mask.any() else pd.DataFrame()
    long_exits = (
        all_exits[all_exits["trade_type"] == "LONG_EXIT"]
        if not all_exits.empty
        else pd.DataFrame()
    )
    short_exits = (
        all_exits[all_exits["trade_type"] == "SHORT_EXIT"]
        if not all_exits.empty
        else pd.DataFrame()
    )

    def _win_rate(exits_df):
        if "net_pnl" not in exits_df.columns or len(exits_df) == 0:
            return 0.0
        return (exits_df["net_pnl"] > 0).mean() * 100

    def _total_pnl(exits_df):
        if "net_pnl" not in exits_df.columns or len(exits_df) == 0:
            return 0.0
        return exits_df["net_pnl"].sum()

    def _avg_pnl(exits_df):
        if "net_pnl" not in exits_df.columns or len(exits_df) == 0:
            return 0.0
        return exits_df["net_pnl"].mean()

    def _median_holding(exits_df):
        if "holding_days" not in exits_df.columns or len(exits_df) == 0:
            return 0.0
        return exits_df["holding_days"].median()

    overall_win = _win_rate(all_exits)
    long_win = _win_rate(long_exits)
    short_win = _win_rate(short_exits)
    long_pnl = _total_pnl(long_exits)
    short_pnl = _total_pnl(short_exits)

    # ── Print summary (mirrors portfolio backtester format) ─────────────
    print(f"\n{'=' * 70}")
    print("SIGNAL-BASED BACKTEST RESULTS")
    print(f"{'=' * 70}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Annualized Return: {ann_return:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.3f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Calmar Ratio: {calmar:.3f}")
    print(f"\nLONG TRADES:")
    print(f"  Total Trades: {len(long_exits)}")
    print(f"  Win Rate: {long_win:.2f}%")
    print(f"  Total P&L: ₹{long_pnl:,.2f}")
    print(f"  Avg P&L: ₹{_avg_pnl(long_exits):,.2f}")
    print(f"  Median Holding: {_median_holding(long_exits):.1f} days")
    print(f"\nSHORT TRADES:")
    print(f"  Total Trades: {len(short_exits)}")
    print(f"  Win Rate: {short_win:.2f}%")
    print(f"  Total P&L: ₹{short_pnl:,.2f}")
    print(f"  Avg P&L: ₹{_avg_pnl(short_exits):,.2f}")
    print(f"  Median Holding: {_median_holding(short_exits):.1f} days")
    print(f"\nOVERALL:")
    print(f"  Overall Win Rate: {overall_win:.2f}%")
    print(f"  Final Value: ₹{final_value:,.2f}")
    print(f"{'=' * 70}\n")

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "annual_volatility": ann_vol,
        "final_value": final_value,
        "overall_win_rate": overall_win,
        "long_win_rate": long_win,
        "short_win_rate": short_win,
        "long_pnl": long_pnl,
        "short_pnl": short_pnl,
        "avg_pnl_per_trade": _avg_pnl(all_exits),
        "median_holding_days": _median_holding(all_exits),
        "n_long_trades": len(long_exits),
        "n_short_trades": len(short_exits),
    }


def _empty_metrics() -> Dict[str, Any]:
    """Return zeroed metrics when no data."""
    return {
        "total_return": 0.0,
        "annualized_return": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
        "calmar_ratio": 0.0,
        "annual_volatility": 0.0,
        "final_value": 0.0,
        "overall_win_rate": 0.0,
        "long_win_rate": 0.0,
        "short_win_rate": 0.0,
        "long_pnl": 0.0,
        "short_pnl": 0.0,
        "avg_pnl_per_trade": 0.0,
        "median_holding_days": 0.0,
        "n_long_trades": 0,
        "n_short_trades": 0,
    }
