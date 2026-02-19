"""
Corporate-action loader.

Loads dividends, bonus issues, and stock splits, then shifts each
ex-date to the **previous trading day**.
"""

from __future__ import annotations

import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backtest.config import BacktestConfig


def load_corporate_actions(
    cfg: "BacktestConfig",
    trading_dates_series: pd.Series,
) -> pd.DataFrame:
    """
    Return a single DataFrame with columns:
        Ticker, Ex-Date, Original_Ex-Date, Type, Rs. per share (dividends only)

    *trading_dates_series* is a pd.Series of all trading dates used to
    shift ex-dates to the previous trading day.
    """
    print("[1.5/10] Loading corporate actions …")

    # ── Dividends ───────────────────────────────────────────────────────
    dividends = pd.read_csv(cfg.dividends_file)
    dividends["Ex-Date"] = pd.to_datetime(
        dividends["Ex-Date"], format="%d-%m-%Y", errors="coerce"
    )
    dividends.dropna(subset=["Ticker", "Ex-Date", "Rs. per share"], inplace=True)
    div_df = dividends.copy()
    div_df["Type"] = "Dividend"

    # ── Bonus ───────────────────────────────────────────────────────────
    bonus = pd.read_csv(cfg.bonus_file)
    bonus["XB Date"] = pd.to_datetime(bonus["XB Date"], errors="coerce")
    bonus.dropna(subset=["Ticker", "XB Date"], inplace=True)
    bonus_df = bonus[["Ticker", "XB Date"]].copy()
    bonus_df.rename(columns={"XB Date": "Ex-Date"}, inplace=True)
    bonus_df["Type"] = "Bonus"

    # ── Splits ──────────────────────────────────────────────────────────
    splits = pd.read_csv(cfg.splits_file)
    splits["X Date"] = pd.to_datetime(splits["X Date"], errors="coerce")
    splits.dropna(subset=["Ticker", "X Date"], inplace=True)
    split_df = splits[["Ticker", "X Date"]].copy()
    split_df.rename(columns={"X Date": "Ex-Date"}, inplace=True)
    split_df["Type"] = "Split"

    # ── Merge ───────────────────────────────────────────────────────────
    corp = pd.concat([div_df, bonus_df, split_df], ignore_index=True)
    corp.sort_values(by=["Ticker", "Ex-Date"], inplace=True)
    corp["Ex-Date"] = pd.to_datetime(corp["Ex-Date"])

    # ── Shift ex-date → previous trading day ────────────────────────────
    corp["Original_Ex-Date"] = corp["Ex-Date"].copy()
    corp["Ex-Date"] = corp["Ex-Date"].apply(
        lambda d: _shift_to_prev_trading_day(d, trading_dates_series)
    )
    corp = corp.dropna(subset=["Ex-Date"])

    n_div = (corp["Type"] == "Dividend").sum()
    n_bon = (corp["Type"] == "Bonus").sum()
    n_spl = (corp["Type"] == "Split").sum()
    print(
        f"  Loaded {len(corp)} corporate actions "
        f"(Div: {n_div}, Bonus: {n_bon}, Split: {n_spl})"
    )

    return corp

# ─────────────────────────────────────────────────────────────────────────
def _shift_to_prev_trading_day(
    ex_date: pd.Timestamp, trading_dates_series: pd.Series
) -> pd.Timestamp | None:
    """Return the trading day immediately before *ex_date*, or None."""
    prev = trading_dates_series[trading_dates_series < ex_date]
    return prev.iloc[-1] if len(prev) > 0 else None
