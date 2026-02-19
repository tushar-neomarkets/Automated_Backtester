"""
Transaction-cost models.

The engine calls ``model.calculate(price, quantity)`` at every
entry / exit to compute the cost in absolute rupee terms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseCostModel(ABC):
    @abstractmethod
    def calculate(self, price: float, quantity: int) -> float:
        """Return the transaction cost in ₹."""
        ...


class ZeroCost(BaseCostModel):
    """No transaction cost."""

    def calculate(self, price: float, quantity: int) -> float:
        return 0.0


class FlatBPS(BaseCostModel):
    """
    Flat basis-point cost on notional.

    Replicates the monolith:
        ``txn_cost = quantity * price * (bps / 10_000)``
    """

    def __init__(self, bps: float):
        self.bps = bps

    def calculate(self, price: float, quantity: int) -> float:
        return quantity * price * (self.bps / 10_000)
