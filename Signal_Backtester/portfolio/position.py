"""
Position: a filled strategy with all leg-level entry data.

A Position knows how to compute its own:
  • ``entry_value`` — capital deployed at entry (margin + net option cost)
  • ``calc_exit_pnl`` — realised P&L when the position is closed
  • ``calc_unrealised_pnl`` — mark-to-market unrealised P&L

Supports FUT, CASH, CE, and PE legs uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from backtest.instruments.leg import Leg, LegPosition


@dataclass
class Position:
    """
    A filled strategy position.

    Attributes
    ----------
    ticker               : NSE symbol
    side                 : ``'long'`` or ``'short'``
    quantity             : number of contracts / shares
    entry_date           : date the position was opened
    regime               : ``'BULLISH'`` or ``'BEARISH'`` at entry
    contract_label       : contract-expiry cycle (``'cm'`` / ``'nm'``
                           / ``'none'`` for cash-only strategies)
    legs                 : list of filled ``LegPosition`` objects
    """

    ticker: str
    side: str
    quantity: int
    entry_date: pd.Timestamp
    regime: str
    contract_label: str
    legs: List[LegPosition] = field(default_factory=list)

    # ── Derived properties ──────────────────────────────────────────────
    @property
    def entry_value(self) -> float:
        """
        Capital deployed at entry (always positive).

        Futures / Cash: ``+qty × price`` (notional / margin).
        Options: ``direction × qty × premium`` (pay if bought, receive if sold).
        """
        return sum(lp.entry_cost(self.quantity) for lp in self.legs)

    @property
    def anchor_entry_price(self) -> float:
        """
        Entry price of the primary directional leg (FUT or CASH).

        Used for OTM calculation reference and trade-log reporting.
        Priority: FUT > CASH.
        """
        for lp in self.legs:
            if lp.leg.is_futures:
                return lp.entry_price
        for lp in self.legs:
            if lp.leg.is_cash:
                return lp.entry_price
        return np.nan

    @property
    def futures_entry_price(self) -> float:
        """Entry price of the futures leg (NaN if no futures leg)."""
        for lp in self.legs:
            if lp.leg.is_futures:
                return lp.entry_price
        return np.nan

    @property
    def cash_entry_price(self) -> float:
        """Entry price of the cash leg (NaN if no cash leg)."""
        for lp in self.legs:
            if lp.leg.is_cash:
                return lp.entry_price
        return np.nan

    # ── Per-leg accessors (for trade-log compatibility) ─────────────────
    def _option_leg(self, option_type: str) -> Optional[LegPosition]:
        for lp in self.legs:
            if lp.leg.option_type == option_type:
                return lp
        return None

    def _leg_by_instrument(self, instrument: str) -> Optional[LegPosition]:
        for lp in self.legs:
            if lp.leg.instrument == instrument:
                return lp
        return None

    @property
    def put_leg(self) -> Optional[LegPosition]:
        return self._option_leg("PE")

    @property
    def call_leg(self) -> Optional[LegPosition]:
        return self._option_leg("CE")

    @property
    def cash_leg(self) -> Optional[LegPosition]:
        return self._leg_by_instrument("CASH")

    @property
    def futures_leg(self) -> Optional[LegPosition]:
        return self._leg_by_instrument("FUT")

    @property
    def put_strike(self) -> float:
        lp = self.put_leg
        return lp.strike if lp else np.nan

    @property
    def call_strike(self) -> float:
        lp = self.call_leg
        return lp.strike if lp else np.nan

    @property
    def put_premium(self) -> float:
        lp = self.put_leg
        return lp.entry_price if lp else 0.0

    @property
    def call_premium(self) -> float:
        lp = self.call_leg
        return lp.entry_price if lp else 0.0

    @property
    def has_cash_leg(self) -> bool:
        return self.cash_leg is not None

    @property
    def has_futures_leg(self) -> bool:
        return self.futures_leg is not None

    @property
    def has_expiry_legs(self) -> bool:
        """True if position has any legs with expiry (FUT or options)."""
        return any(lp.leg.has_expiry for lp in self.legs)

    # ── P&L calculations ───────────────────────────────────────────────
    def calc_leg_pnls(
        self, exit_prices: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute per-leg P&L given a dict of current prices.

        Parameters
        ----------
        exit_prices : ``{'FUT': price, 'PE': price, 'CE': price, 'CASH': price}``
                      Only keys that match held legs are required.
                      Missing keys ⇒ that leg's P&L = 0.

        Returns
        -------
        dict with keys ``'FUT'``, ``'PE'``, ``'CE'``, ``'CASH'`` → per-leg P&L
        """
        pnls: Dict[str, float] = {}
        for lp in self.legs:
            key = lp.leg.instrument
            if key in exit_prices:
                pnls[key] = lp.calc_pnl(exit_prices[key], self.quantity)
            else:
                pnls[key] = 0.0
        return pnls

    def calc_total_pnl(self, exit_prices: Dict[str, float]) -> float:
        """Sum of all leg P&Ls."""
        return sum(self.calc_leg_pnls(exit_prices).values())

    def calc_unrealised_pnl(self, current_prices: Dict[str, float]) -> float:
        """
        Unrealised P&L = Σ (leg.direction × qty × (current − entry))
        for all legs.  Same formula as ``calc_total_pnl``.
        """
        return self.calc_total_pnl(current_prices)

    # ── Convenience for NAV (long side) ─────────────────────────────────
    def calc_mtm_value_long(self, current_prices: Dict[str, float]) -> float:
        """
        Mark-to-market NAV contribution for a **long** position.

        Returns ``Σ(leg.direction × qty × current_price)`` which equals:
          ``+qty × anchor_price + qty × put_price − qty × call_price``
        """
        total = 0.0
        for lp in self.legs:
            key = lp.leg.instrument
            if key in current_prices:
                total += lp.mtm_value(current_prices[key], self.quantity)
        return total

    # ── Serialisation helpers (for trade log) ───────────────────────────
    def to_entry_log(
        self, date: pd.Timestamp, txn_cost: float, trade_type: str
    ) -> Dict[str, Any]:
        """Generate a trade-log row for an entry event."""
        return {
            "trade_type": trade_type,
            "date": date,
            "ticker": self.ticker,
            "quantity": self.quantity,
            "anchor_entry_price": self.anchor_entry_price,
            "futures_entry_price": self.futures_entry_price,
            "cash_entry_price": self.cash_entry_price,
            "put_strike": self.put_strike,
            "put_premium_paid": (
                self.put_leg.entry_price
                if self.put_leg and self.put_leg.leg.direction == +1
                else 0.0
            ),
            "put_premium_received": (
                self.put_leg.entry_price
                if self.put_leg and self.put_leg.leg.direction == -1
                else 0.0
            ),
            "call_strike": self.call_strike,
            "call_premium_paid": (
                self.call_leg.entry_price
                if self.call_leg and self.call_leg.leg.direction == +1
                else 0.0
            ),
            "call_premium_received": (
                self.call_leg.entry_price
                if self.call_leg and self.call_leg.leg.direction == -1
                else 0.0
            ),
            "entry_date": self.entry_date,
            "holding_days": 0,
            "gross_pnl": 0,
            "txn_cost": txn_cost,
            "net_pnl": -txn_cost,
            "return_pct": 0,
            "regime": self.regime,
            "contract_label": self.contract_label,
        }

    def to_exit_log(
        self,
        date: pd.Timestamp,
        settlement_price: float,
        leg_pnls: Dict[str, float],
        gross_pnl: float,
        txn_cost: float,
        net_pnl: float,
        regime_now: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Generate a trade-log row for an exit event."""
        return {
            "trade_type": f"{self.side.upper()}_EXIT",
            "date": date,
            "ticker": self.ticker,
            "quantity": self.quantity,
            "anchor_entry_price": self.anchor_entry_price,
            "futures_entry_price": self.futures_entry_price,
            "cash_entry_price": self.cash_entry_price,
            "settlement_price": settlement_price,
            "put_strike": self.put_strike,
            "put_pnl": leg_pnls.get("PE", 0.0),
            "call_strike": self.call_strike,
            "call_pnl": leg_pnls.get("CE", 0.0),
            "futures_pnl": leg_pnls.get("FUT", 0.0),
            "cash_pnl": leg_pnls.get("CASH", 0.0),
            "entry_date": self.entry_date,
            "holding_days": (date - self.entry_date).days,
            "gross_pnl": gross_pnl,
            "txn_cost": txn_cost,
            "net_pnl": net_pnl,
            "return_pct": (
                (net_pnl / self.entry_value) * 100
                if self.entry_value
                else 0.0
            ),
            "regime": regime_now,
            "reason": reason,
            "contract_label": self.contract_label,
        }