"""
Performance metrics computed from standardised daily-PnL and trade-log
DataFrames.

Metrics:
  • Total & annualised return (CAGR)
  • Annualised volatility
  • Sharpe ratio
  • Maximum drawdown (MDD)
  • Calmar ratio (CAGR / |MDD|)
  • Win rates (overall, long, short, by regime)
  • P&L breakdowns by side and regime
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd


def compute_metrics(
    df_daily: pd.DataFrame,
    df_trades: pd.DataFrame,
    initial_capital: float,
) -> Dict[str, Any]:
    """
    Compute all performance metrics.

    Parameters
    ----------
    df_daily        : daily PnL DataFrame (must have ``total_value``, ``regime``)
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

    ann_return = ((1 + total_return / 100) ** (1 / years) - 1) * 100 if years > 0 else 0.0
    ann_vol = df_daily["daily_return"].std() * np.sqrt(252) * 100
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    max_dd = df_daily["drawdown"].min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    # ── Trade-level stats ───────────────────────────────────────────────
    exit_mask = df_trades["trade_type"].str.contains("EXIT") if not df_trades.empty else pd.Series(dtype=bool)
    all_exits = df_trades[exit_mask] if not df_trades.empty else pd.DataFrame()
    long_exits = all_exits[all_exits["trade_type"] == "LONG_EXIT"] if not all_exits.empty else pd.DataFrame()
    short_exits = all_exits[all_exits["trade_type"] == "SHORT_EXIT"] if not all_exits.empty else pd.DataFrame()

    def _win_rate(exits_df):
        return (exits_df["net_pnl"] > 0).mean() * 100 if len(exits_df) > 0 else 0.0

    def _total_pnl(exits_df):
        return exits_df["net_pnl"].sum() if len(exits_df) > 0 else 0.0

    overall_win = _win_rate(all_exits)
    long_win = _win_rate(long_exits)
    short_win = _win_rate(short_exits)

    long_pnl = _total_pnl(long_exits)
    short_pnl = _total_pnl(short_exits)

    # ── Regime breakdown ────────────────────────────────────────────────
    bullish_exits = all_exits[all_exits["regime"] == "BULLISH"] if not all_exits.empty else pd.DataFrame()
    bearish_exits = all_exits[all_exits["regime"] == "BEARISH"] if not all_exits.empty else pd.DataFrame()

    bullish_win = _win_rate(bullish_exits)
    bearish_win = _win_rate(bearish_exits)
    bullish_pnl = _total_pnl(bullish_exits)
    bearish_pnl = _total_pnl(bearish_exits)

    total_days = len(df_daily)
    bullish_days = (df_daily["regime"] == "BULLISH").sum()
    bearish_days = (df_daily["regime"] == "BEARISH").sum()

    # ── Print summary ────────────────────────────────
    print(f"\n{'=' * 80}")
    print("LONG-SHORT BACKTEST RESULTS WITH DYNAMIC ALLOCATION")
    print(f"{'=' * 80}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Annualized Return: {ann_return:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.3f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Calmar Ratio: {calmar:.3f}")
    print(f"\nREGIME ANALYSIS:")
    print(f"  Bullish Days: {bullish_days} ({bullish_days / total_days * 100:.1f}%)" if total_days else "")
    print(f"  Bearish Days: {bearish_days} ({bearish_days / total_days * 100:.1f}%)" if total_days else "")
    print(f"  Bullish Regime P&L: ₹{bullish_pnl:,.2f} (Win Rate: {bullish_win:.1f}%)")
    print(f"  Bearish Regime P&L: ₹{bearish_pnl:,.2f} (Win Rate: {bearish_win:.1f}%)")
    print(f"\nLONG BOOK:")
    print(f"  Total Trades: {len(long_exits)}")
    print(f"  Win Rate: {long_win:.2f}%")
    print(f"  Total P&L: ₹{long_pnl:,.2f}")
    print(f"\nSHORT BOOK:")
    print(f"  Total Trades: {len(short_exits)}")
    print(f"  Win Rate: {short_win:.2f}%")
    print(f"  Total P&L: ₹{short_pnl:,.2f}")
    print(f"\nOVERALL:")
    print(f"  Overall Win Rate: {overall_win:.2f}%")
    print(f"  Final Value: ₹{final_value:,.2f}")
    print(f"{'=' * 80}\n")

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "annual_volatility": ann_vol,
        "final_value": final_value,
        "total_transaction_costs": 0.0,  # filled by caller
        "overall_win_rate": overall_win,
        "long_win_rate": long_win,
        "short_win_rate": short_win,
        "long_pnl": long_pnl,
        "short_pnl": short_pnl,
        "bullish_pnl": bullish_pnl,
        "bearish_pnl": bearish_pnl,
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
        "total_transaction_costs": 0.0,
        "overall_win_rate": 0.0,
        "long_win_rate": 0.0,
        "short_win_rate": 0.0,
        "long_pnl": 0.0,
        "short_pnl": 0.0,
        "bullish_pnl": 0.0,
        "bearish_pnl": 0.0,
        "n_long_trades": 0,
        "n_short_trades": 0,
    }
