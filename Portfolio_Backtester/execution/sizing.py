"""
Position-sizing utilities.

Replicates the monolith's sizing logic:
    ``quantity = int((allocation - txn_cost) / futures_price)``
"""

from __future__ import annotations


def compute_quantity(
    allocation: float,
    futures_price: float,
    txn_cost: float = 0.0,
) -> int:
    """
    Compute the integer quantity of futures contracts.

    Parameters
    ----------
    allocation    : capital allocated to this position (₹)
    futures_price : per-unit futures price
    txn_cost      : estimated transaction cost to deduct first

    Returns
    -------
    int — number of contracts (≥ 0)
    """
    if futures_price <= 0:
        return 0
    return max(int((allocation - txn_cost) / futures_price), 0)
