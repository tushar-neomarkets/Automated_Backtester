"""
Abstract base class for all signal generators.

Every signal must produce a DataFrame with the contract columns:
    ``rebalance_date | ticker | signal | price``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import pandas as pd


class BaseSignal(ABC):
    """
    Interface that every signal generator must implement.

    The engine calls ``generate_all(rebalance_dates)`` once, and the
    result is a DataFrame of ``(rebalance_date, ticker, signal, price)``
    rows that the engine uses for portfolio construction.
    """

    @abstractmethod
    def generate_all(
        self,
        rebalance_dates: List[pd.Timestamp],
    ) -> pd.DataFrame:
        """
        Compute signals for every rebalance date.

        Returns
        -------
        DataFrame with columns:
            rebalance_date, ticker, signal, price
        """
        ...
