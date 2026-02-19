"""
Instrument leg definitions.

A **Leg** is a *template*: instrument type + direction + OTM offset.
A **LegPosition** is a *filled* leg: a Leg that has been executed with
an entry price and (for options) a strike price.

Supported instruments: ``FUT``, ``CE``, ``PE``, ``CASH``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Leg:
    """
    Template for one instrument leg of a strategy.

    Parameters
    ----------
    instrument : ``'FUT'``, ``'CE'``, ``'PE'``, or ``'CASH'``
    direction  : ``+1`` (long / buy) or ``-1`` (short / sell)
    otm_offset : fraction of anchor price for OTM strikes
                 (``0.0`` for ATM / futures / cash, ``0.05`` for 5 % OTM)
    """

    instrument: str    # 'FUT', 'CE', 'PE', 'CASH'
    direction: int     # +1 or -1
    otm_offset: float  # 0.0 for FUT / CASH

    @property
    def is_futures(self) -> bool:
        return self.instrument == "FUT"

    @property
    def is_option(self) -> bool:
        return self.instrument in ("CE", "PE")

    @property
    def is_cash(self) -> bool:
        return self.instrument == "CASH"

    @property
    def option_type(self) -> str | None:
        """Return ``'CE'`` / ``'PE'`` or ``None`` for futures/cash."""
        return self.instrument if self.is_option else None

    @property
    def needs_fno_data(self) -> bool:
        """True if this leg requires FnO API data (futures or options)."""
        return self.is_futures or self.is_option

    @property
    def needs_cash_data(self) -> bool:
        """True if this leg requires cash equity price data."""
        return self.is_cash

    @property
    def has_expiry(self) -> bool:
        """Cash has no expiry cycle; futures and options do."""
        return not self.is_cash


@dataclass
class LegPosition:
    """
    A leg that has been executed — carries entry-time market data.

    Attributes
    ----------
    leg         : the Leg template that was filled
    entry_price : futures close / cash close / option premium at entry
    strike      : option strike price (``np.nan`` for futures and cash)
    """

    leg: Leg
    entry_price: float
    strike: float = np.nan

    # ── PnL ─────────────────────────────────────────────────────────────
    def calc_pnl(self, exit_price: float, quantity: int) -> float:
        """
        Signed P&L for this leg.

        ``direction * quantity * (exit_price - entry_price)``

        Works uniformly for FUT, CASH, CE, and PE.
        """
        return self.leg.direction * quantity * (exit_price - self.entry_price)

    # ── Entry-value contribution ────────────────────────────────────────
    def entry_cost(self, quantity: int) -> float:
        """
        Cash outflow at entry for this leg (positive = we pay).

        • Futures / Cash: always ``+qty * price`` (notional deployed).
        • Options: ``direction * qty * premium``
                   (+ve if bought, −ve if sold → net credit).
        """
        if self.leg.is_futures or self.leg.is_cash:
            return quantity * self.entry_price
        return self.leg.direction * quantity * self.entry_price

    # ── Current mark-to-market value contribution ───────────────────────
    def mtm_value(self, current_price: float, quantity: int) -> float:
        """
        Contribution to portfolio NAV from this leg at current market price.

        Uses ``direction * qty * current_price`` so that:
          • Long legs contribute positively when price rises.
          • Short (sold) legs are liabilities (negative contribution).

        **Futures / Cash exception**: For consistent NAV with the monolith,
        futures and cash always contribute ``+qty * current_price`` on the
        long side.  For shorts the portfolio uses
        ``entry_value + unrealized`` instead — so this method is only
        called on the long side's legs.  See ``Portfolio.mark_to_market``.
        """
        return self.leg.direction * quantity * current_price