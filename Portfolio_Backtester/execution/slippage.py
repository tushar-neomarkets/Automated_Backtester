"""
Slippage models.

Slippage adjusts the effective execution price.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseSlippage(ABC):
    @abstractmethod
    def adjust(self, price: float, direction: int) -> float:
        """
        Return the effective execution price after slippage.

        Parameters
        ----------
        price     : quoted market price
        direction : ``+1`` = buying, ``-1`` = selling
        """
        ...


class ZeroSlippage(BaseSlippage):
    """No slippage — execution at quoted price."""

    def adjust(self, price: float, direction: int) -> float:
        return price


class FixedPctSlippage(BaseSlippage):
    """
    Fixed percentage slippage.

    Buying  → price * (1 + pct)  (we pay more)
    Selling → price * (1 − pct)  (we receive less)
    """

    def __init__(self, pct: float = 0.001):
        self.pct = pct

    def adjust(self, price: float, direction: int) -> float:
        return price * (1.0 + direction * self.pct)
