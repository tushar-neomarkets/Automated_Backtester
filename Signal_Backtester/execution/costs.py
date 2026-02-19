"""
Execution primitives: instrument legs, cost models, and position sizing.

Inlined from the portfolio backtester to keep signal_bt fully standalone.
"""

from __future__ import annotations

from dataclasses import dataclass


# ═══════════════════════════════════════════════════════════════════════════
# LEG — instrument template
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Leg:
    """
    Template for one instrument leg.

    Parameters
    ----------
    instrument : ``'FUT'``, ``'CE'``, ``'PE'``, or ``'CASH'``
    direction  : ``+1`` (long) or ``-1`` (short)
    otm_offset : OTM fraction (``0.0`` for FUT / CASH / ATM)
    """
    instrument: str
    direction: int
    otm_offset: float = 0.0

    @property
    def is_futures(self) -> bool:
        return self.instrument == "FUT"

    @property
    def is_option(self) -> bool:
        return self.instrument in ("CE", "PE")

    @property
    def is_cash(self) -> bool:
        return self.instrument == "CASH"


# ═══════════════════════════════════════════════════════════════════════════
# COST MODELS
# ═══════════════════════════════════════════════════════════════════════════

class BaseCostModel:
    """Base class for transaction cost calculators."""
    def calculate(self, price: float, quantity: int) -> float:
        raise NotImplementedError


class FlatBPS(BaseCostModel):
    """Flat basis-point cost on notional."""
    def __init__(self, bps: float):
        self.bps = bps

    def calculate(self, price: float, quantity: int) -> float:
        return abs(price * quantity * self.bps / 10_000)


class ZeroCost(BaseCostModel):
    """No transaction costs."""
    def calculate(self, price: float, quantity: int) -> float:
        return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# SIZING
# ═══════════════════════════════════════════════════════════════════════════

def compute_quantity(allocation: float, price: float, txn_per_unit: float = 0.0) -> int:
    """Number of whole units that fit in allocation after costs."""
    if price <= 0:
        return 0
    return int(allocation / (price + txn_per_unit))