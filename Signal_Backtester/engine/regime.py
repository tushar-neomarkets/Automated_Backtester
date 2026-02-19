"""
Regime detection.

Compares the Nifty-50 daily close to a chosen EMA to determine
whether the market is in a bullish or bearish regime.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd


class EMARegime:
    """
    EMA-crossover regime detector.

    Bullish when ``close ≥ EMA``, bearish otherwise.

    Parameters
    ----------
    nifty_df : Nifty daily DataFrame (must have ``Date_naive``,
               ``close``, and ``EMA_<span>`` columns)
    ema_col  : column name for the EMA to compare against
    """

    def __init__(self, nifty_df: pd.DataFrame, ema_col: str):
        self.nifty_df = nifty_df
        self.ema_col = ema_col

    def detect(self, date: pd.Timestamp) -> bool:
        """
        Return ``True`` if the regime is bullish on *date*.

        Falls back to ``True`` if no Nifty data exists for the date.
        """
        row = self.nifty_df[
            self.nifty_df["Date_naive"]
            == pd.to_datetime(date).normalize()
        ]
        if row.empty:
            return True  # default fallback (matches monolith)

        close = row.iloc[0]["close"]
        ema = row.iloc[0][self.ema_col]
        return close >= ema

    def get_allocations(
        self,
        is_bullish: bool,
        bullish_long: float,
        bullish_short: float,
        bearish_long: float,
        bearish_short: float,
    ) -> Tuple[float, float]:
        """Return ``(long_allocation, short_allocation)`` for the regime."""
        if is_bullish:
            return bullish_long, bullish_short
        return bearish_long, bearish_short
