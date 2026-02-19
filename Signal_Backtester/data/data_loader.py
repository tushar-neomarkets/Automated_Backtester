"""
Data loading and preparation.

Loads:
  • Expiry calendar (monthly)
  • Nifty-50 constituent weights (time-varying)
  • Adjusted cash close prices (all FnO names)
  • Nifty-50 index 15-min data → daily close + EMA columns
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from datetime import timedelta
from typing import List

from backtest.config import BacktestConfig


# ─────────────────────────────────────────────────────────────────────────
# helper: parse the constituent-weightage column headers into timestamps
# ─────────────────────────────────────────────────────────────────────────
def _parse_weightage_date(col):
    """Convert header like 'Jan-24' to month-end Timestamp."""
    if pd.isna(col) or col in ("Company Name", "NSE symbol"):
        return col
    try:
        return pd.to_datetime(col, format="%b-%y").to_period("M").to_timestamp("M")
    except Exception:
        try:
            return pd.to_datetime(col)
        except Exception:
            return pd.NaT


# ─────────────────────────────────────────────────────────────────────────
# Nifty index fetch helper (via marketdata package)
# ─────────────────────────────────────────────────────────────────────────
def _fetch_nifty_history(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch NIFTY 50 15-min bars in yearly chunks, return raw DataFrame."""
    from marketdata import Index

    index_api = Index()
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    chunks: List[pd.DataFrame] = []
    current_start = start

    while current_start < end:
        current_end = min(
            current_start + pd.DateOffset(years=1) - pd.Timedelta(days=1), end
        )
        print(f"  Fetching Nifty: {current_start.date()} → {current_end.date()}")

        df_part = index_api.get_prices(
            "NIFTY 50",
            current_start.strftime("%Y-%m-%d"),
            current_end.strftime("%Y-%m-%d"),
            interval="15m",
            columns="ohlc",
        )

        if df_part is not None and len(df_part) > 0:
            df_part = df_part.rename(columns={"timestamp": "datetime"})
            chunks.append(df_part)

        current_start = current_end + timedelta(days=1)

    if not chunks:
        return pd.DataFrame()

    full_df = pd.concat(chunks, ignore_index=True)
    full_df.sort_values("datetime", inplace=True)
    return full_df


# ═══════════════════════════════════════════════════════════════════════════
# DataStore: single object that holds every shared dataset
# ═══════════════════════════════════════════════════════════════════════════

class DataStore:
    """Loads and stores all static datasets required by the engine."""

    def __init__(self, cfg: BacktestConfig):
        self.cfg = cfg

        # Populated by load()
        self.raw_expiry_dates: List[pd.Timestamp] = []
        self.monthly_expiry_set: set = set()
        self.nifty_constituents: pd.DataFrame = pd.DataFrame()
        self.df_cash: pd.DataFrame = pd.DataFrame()
        self.price_pivot: pd.DataFrame = pd.DataFrame()
        self.all_dates: List[pd.Timestamp] = []
        self.nifty_df: pd.DataFrame = pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────
    def load(self) -> "DataStore":
        """Run the full load pipeline.  Returns *self* for chaining."""
        self._load_expiry_dates()
        self._load_constituents()
        self._load_cash_prices()
        self._load_nifty_index()
        return self

    # ─── Expiry calendar ────────────────────────────────────────────────
    def _load_expiry_dates(self) -> None:
        print("[1/10] Loading expiry calendar …")
        trading_days = pd.read_excel(self.cfg.expiry_file_path)
        trading_days["Current Month"] = pd.to_datetime(trading_days["Current Month"])

        raw = sorted(trading_days["Current Month"].dropna().unique())
        self.raw_expiry_dates = [
            pd.Timestamp(d) for d in raw if d >= pd.Timestamp("2016-01-01")
        ]
        self.monthly_expiry_set = set(self.raw_expiry_dates)

    # ─── Nifty-50 constituent weights ───────────────────────────────────
    def _load_constituents(self) -> None:
        print("  Loading constituents + name mapping …")
        nifty = pd.read_csv(self.cfg.nifty_constituents_path)
        nifty.columns = [_parse_weightage_date(c) for c in nifty.columns]

        mapping = pd.read_csv(self.cfg.name_mapping_path)
        nifty = nifty.merge(mapping, how="left", on="Company Name")
        nifty.drop(columns=["Company Name"], errors="ignore", inplace=True)
        nifty.set_index("NSE symbol", inplace=True)
        nifty = nifty.loc[:, nifty.columns.notna()]

        self.nifty_constituents = nifty

    # ─── Adjusted cash close prices ─────────────────────────────────────
    def _load_cash_prices(self) -> None:
        print("  Loading cash close prices …")
        df = pd.read_csv(self.cfg.cash_close_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Ticker", "Date"]).drop_duplicates(
            subset=["Ticker", "Date"], keep="last"
        )
        self.df_cash = df
        self.price_pivot = df.pivot(index="Date", columns="Ticker", values="Close")
        self.all_dates = sorted(self.price_pivot.index)

    # ─── Nifty-50 daily close + EMA columns ────────────────────────────
    def _load_nifty_index(self) -> None:
        print("[2/10] Loading Nifty data and calculating EMAs …")
        raw = _fetch_nifty_history(self.cfg.start_date, self.cfg.end_date)

        if raw.empty:
            print("  WARNING: No Nifty data fetched.")
            return

        raw = raw.rename(columns={"timestamp": "datetime"})
        raw.sort_values("datetime", inplace=True)
        raw.set_index("datetime", inplace=True)

        daily = raw.resample("D").agg({"close": "last"}).reset_index()
        daily["Date"] = pd.to_datetime(daily["datetime"], format="%Y-%m-%d")
        daily = daily.dropna(subset=["close"])

        # Pre-compute several EMA spans used by the regime detector
        for span in (21, 63, 126, 252):
            daily[f"EMA_{span}"] = daily["close"].ewm(span=span, adjust=False).mean()

        daily["Date_naive"] = pd.to_datetime(daily["Date"]).dt.tz_localize(None)

        self.nifty_df = daily

    # ─── Convenience helpers ────────────────────────────────────────────
    def trading_dates_in_range(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> List[pd.Timestamp]:
        """Return sorted list of trading dates within [start, end]."""
        return [d for d in self.all_dates if start <= d <= end]

    def get_trading_dates_series(self) -> pd.Series:
        """Pandas Series of all trading dates (used by corp-actions)."""
        return pd.to_datetime(pd.Series(self.all_dates))
