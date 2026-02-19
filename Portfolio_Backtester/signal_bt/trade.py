"""
Trade: a filled signal with all leg-level entry/exit data.

Mirrors ``portfolio/position.py`` from the portfolio backtester but
adapted for signal-based trading:
  • A **TradeLeg** is a filled leg with entry/exit prices + greeks
  • A **Trade** is one or more TradeLeg objects opened on the same signal

Key differences from Position:
  • Carries explicit entry/exit *timestamps* (not just dates)
  • Stores greeks at entry and exit
  • Tracks rolling events
  • Supports overlapping trades on the same ticker
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd

from backtest.instruments.leg import Leg, LegPosition


# ═══════════════════════════════════════════════════════════════════════════
# TRADE LEG — a filled leg with greeks
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class TradeLeg:
    """
    One executed leg of a trade — extends ``LegPosition`` with greeks
    and exit data.

    Attributes
    ----------
    leg             : the Leg template (instrument, direction, otm_offset)
    entry_price     : execution price at entry
    entry_timestamp : exact execution time (after delay)
    strike          : option strike (``np.nan`` for FUT / CASH)
    expiry_date     : actual contract expiry date
    expiry_label    : ``'cm'`` / ``'nm'`` / ``'fm'`` / ``'cw'`` / ``'nw'``
    entry_greeks    : ``{iv, delta, gamma, theta, vega, forward, ttm, volume, oi}``
    """

    leg: Leg
    entry_price: float
    entry_timestamp: pd.Timestamp
    strike: float = np.nan
    expiry_date: Optional[date_type] = None
    expiry_label: str = "cm"

    # Greeks at entry
    entry_greeks: Dict[str, Any] = field(default_factory=dict)

    # Mutable — filled on exit
    exit_price: float = np.nan
    exit_timestamp: Optional[pd.Timestamp] = None
    exit_greeks: Dict[str, Any] = field(default_factory=dict)

    # Rolling metadata
    rolled: bool = False
    rolled_from_expiry: str = ""

    # ── PnL (mirrors LegPosition.calc_pnl) ────────────────────────────
    def calc_pnl(self, current_price: float, quantity: int) -> float:
        """``direction * quantity * (current_price − entry_price)``"""
        return self.leg.direction * quantity * (current_price - self.entry_price)

    def entry_cost(self, quantity: int) -> float:
        """Cash outflow at entry (mirrors LegPosition.entry_cost)."""
        if self.leg.is_futures or self.leg.is_cash:
            return quantity * self.entry_price
        return self.leg.direction * quantity * self.entry_price


# ═══════════════════════════════════════════════════════════════════════════
# TRADE — one or more legs opened on the same signal
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Trade:
    """
    A complete trade: entry signal → execution → (optional rolling) → exit.

    Mirrors ``Position`` from the portfolio backtester, extended with:
      • Per-leg greeks
      • Explicit timestamps (not just dates)
      • Rolling tracking
      • Trade-level weight
    """

    trade_id: int
    ticker: str
    direction: int            # +1 = long, −1 = short
    quantity: int
    weight: float
    entry_signal_time: pd.Timestamp
    entry_exec_time: pd.Timestamp
    legs: List[TradeLeg] = field(default_factory=list)
    status: str = "OPEN"      # OPEN | CLOSED | ROLLED

    # Filled on exit
    exit_signal_time: Optional[pd.Timestamp] = None
    exit_exec_time: Optional[pd.Timestamp] = None
    exit_reason: str = ""

    # ── Derived properties (mirror Position) ──────────────────────────

    @property
    def side(self) -> str:
        return "long" if self.direction == 1 else "short"

    @property
    def entry_value(self) -> float:
        """Capital deployed at entry (always positive)."""
        return sum(leg.entry_cost(self.quantity) for leg in self.legs)

    @property
    def anchor_entry_price(self) -> float:
        """Entry price of the primary directional leg (FUT > CASH)."""
        for leg in self.legs:
            if leg.leg.is_futures:
                return leg.entry_price
        for leg in self.legs:
            if leg.leg.is_cash:
                return leg.entry_price
        return np.nan

    @property
    def has_futures_leg(self) -> bool:
        return any(lg.leg.is_futures for lg in self.legs)

    @property
    def has_cash_leg(self) -> bool:
        return any(lg.leg.is_cash for lg in self.legs)

    @property
    def has_option_legs(self) -> bool:
        return any(lg.leg.is_option for lg in self.legs)

    # ── Per-leg accessors (mirror Position) ───────────────────────────

    def _leg_by_instrument(self, instrument: str) -> Optional[TradeLeg]:
        for lg in self.legs:
            if lg.leg.instrument == instrument:
                return lg
        return None

    @property
    def futures_leg(self) -> Optional[TradeLeg]:
        return self._leg_by_instrument("FUT")

    @property
    def cash_leg(self) -> Optional[TradeLeg]:
        return self._leg_by_instrument("CASH")

    @property
    def put_leg(self) -> Optional[TradeLeg]:
        return self._leg_by_instrument("PE")

    @property
    def call_leg(self) -> Optional[TradeLeg]:
        return self._leg_by_instrument("CE")

    # ── PnL calculations (mirror Position) ────────────────────────────

    def calc_leg_pnls(
        self, current_prices: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Per-leg P&L given current prices keyed by instrument.

        Parameters
        ----------
        current_prices : ``{'FUT': price, 'PE': price, 'CE': price, 'CASH': price}``
        """
        pnls: Dict[str, float] = {}
        for lg in self.legs:
            key = lg.leg.instrument
            if key in current_prices:
                pnls[key] = lg.calc_pnl(current_prices[key], self.quantity)
            else:
                pnls[key] = 0.0
        return pnls

    def calc_total_pnl(self, current_prices: Dict[str, float]) -> float:
        """Sum of all leg P&Ls."""
        return sum(self.calc_leg_pnls(current_prices).values())

    def calc_unrealised_pnl(self, current_prices: Dict[str, float]) -> float:
        """Alias matching Position interface."""
        return self.calc_total_pnl(current_prices)

    # ── Serialisation (trade log row) ─────────────────────────────────

    def to_entry_log(self, txn_cost: float) -> Dict[str, Any]:
        """Generate a trade-log row for an ENTRY event."""
        row = self._base_row()
        row["trade_type"] = f"{self.side.upper()}_ENTRY"
        row["holding_days"] = 0
        row["gross_pnl"] = 0.0
        row["txn_cost"] = txn_cost
        row["net_pnl"] = -txn_cost
        row["return_pct"] = 0.0
        row["reason"] = "SIGNAL_ENTRY"
        self._add_leg_fields(row, use_exit=False)
        return row

    def to_exit_log(
        self,
        leg_pnls: Dict[str, float],
        gross_pnl: float,
        txn_cost: float,
        net_pnl: float,
    ) -> Dict[str, Any]:
        """Generate a trade-log row for an EXIT event."""
        row = self._base_row()
        row["trade_type"] = f"{self.side.upper()}_EXIT"
        row["exit_signal_time"] = self.exit_signal_time
        row["exit_exec_time"] = self.exit_exec_time
        row["holding_days"] = (
            (self.exit_exec_time - self.entry_exec_time).total_seconds() / 86400
            if self.exit_exec_time
            else 0
        )
        row["futures_pnl"] = leg_pnls.get("FUT", 0.0)
        row["cash_pnl"] = leg_pnls.get("CASH", 0.0)
        row["put_pnl"] = leg_pnls.get("PE", 0.0)
        row["call_pnl"] = leg_pnls.get("CE", 0.0)
        row["gross_pnl"] = gross_pnl
        row["txn_cost"] = txn_cost
        row["net_pnl"] = net_pnl
        row["return_pct"] = (
            (net_pnl / self.entry_value) * 100 if self.entry_value else 0.0
        )
        row["reason"] = self.exit_reason
        self._add_leg_fields(row, use_exit=True)
        return row

    # ── Internals ─────────────────────────────────────────────────────

    def _base_row(self) -> Dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "ticker": self.ticker,
            "direction": self.direction,
            "side": self.side,
            "quantity": self.quantity,
            "weight": self.weight,
            "entry_signal_time": self.entry_signal_time,
            "entry_exec_time": self.entry_exec_time,
            "anchor_entry_price": self.anchor_entry_price,
            "status": self.status,
        }

    def _add_leg_fields(self, row: Dict, use_exit: bool) -> None:
        """Append per-leg price, strike, expiry, and greeks to the row."""
        for lg in self.legs:
            inst = lg.leg.instrument.lower()
            row[f"{inst}_entry_price"] = lg.entry_price
            row[f"{inst}_strike"] = lg.strike
            row[f"{inst}_expiry_label"] = lg.expiry_label
            row[f"{inst}_expiry_date"] = lg.expiry_date

            # Entry greeks
            for g in ["iv", "delta", "gamma", "theta", "vega", "forward", "ttm"]:
                row[f"{inst}_entry_{g}"] = lg.entry_greeks.get(g)

            if use_exit:
                row[f"{inst}_exit_price"] = lg.exit_price
                for g in ["iv", "delta", "gamma", "theta", "vega", "forward", "ttm"]:
                    row[f"{inst}_exit_{g}"] = lg.exit_greeks.get(g)
