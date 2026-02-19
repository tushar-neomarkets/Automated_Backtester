"""
Strategy = ordered collection of Legs.

Pre-built strategies:
  • ``LONG_COLLAR``       — buy FUT + buy OTM PE + sell OTM CE
  • ``SHORT_COLLAR``      — sell FUT + buy OTM CE + sell OTM PE
  • ``NAKED_LONG``        — buy FUT only
  • ``NAKED_SHORT``       — sell FUT only
  • ``CASH_LONG``         — buy equity (delivery)
  • ``CASH_SHORT``        — short-sell equity
  • ``CASH_COLLAR_LONG``  — buy equity + buy OTM PE + sell OTM CE
  • ``CASH_COLLAR_SHORT`` — short equity + buy OTM CE + sell OTM PE

Use ``Strategy.from_vector([+1, +1, +1, -1], ...)`` to define arbitrary
combinations.  Vector positions: ``[FUT, CASH, PE, CE]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional

from backtest.instruments.leg import Leg


@dataclass
class Strategy:
    """
    An ordered list of Leg templates that together form a trading strategy.

    Parameters
    ----------
    name : human-readable label
    legs : list of ``Leg`` instances
    """

    name: str
    legs: List[Leg] = field(default_factory=list)

    # ── Properties ──────────────────────────────────────────────────────
    @property
    def side(self) -> str:
        """
        ``'long'`` if the primary directional leg is +1, else ``'short'``.

        Priority: FUT > CASH.  If neither exists, falls back to ``'long'``.
        """
        for leg in self.legs:
            if leg.is_futures:
                return "long" if leg.direction == 1 else "short"
        for leg in self.legs:
            if leg.is_cash:
                return "long" if leg.direction == 1 else "short"
        return "long"

    @property
    def futures_leg(self) -> Optional[Leg]:
        for leg in self.legs:
            if leg.is_futures:
                return leg
        return None

    @property
    def cash_leg(self) -> Optional[Leg]:
        for leg in self.legs:
            if leg.is_cash:
                return leg
        return None

    @property
    def option_legs(self) -> List[Leg]:
        return [l for l in self.legs if l.is_option]

    @property
    def needs_fno_data(self) -> bool:
        """True if any leg requires FnO API data."""
        return any(l.needs_fno_data for l in self.legs)

    @property
    def needs_cash_data(self) -> bool:
        """True if any leg requires cash equity price data."""
        return any(l.needs_cash_data for l in self.legs)

    @property
    def has_expiry_legs(self) -> bool:
        """True if any leg has an expiry cycle (FUT or options)."""
        return any(l.has_expiry for l in self.legs)

    # ── Factory: build from compact vector ──────────────────────────────
    @classmethod
    def from_vector(
        cls,
        vector: List[int],
        name: str = "custom",
        otm_offsets: Optional[Dict[str, float]] = None,
    ) -> "Strategy":
        """
        Build a Strategy from a 4-element direction vector.

        Vector layout: ``[FUT, CASH, PE, CE]``
          •  +1 = long / buy
          •  −1 = short / sell
          •   0 = not included

        Parameters
        ----------
        vector      : e.g. ``[+1, 0, +1, -1]`` for a long collar
        name        : strategy label
        otm_offsets : ``{'PE': 0.05, 'CE': 0.05}`` (defaults to 5 % OTM)
        """
        if len(vector) != 4:
            raise ValueError("vector must have exactly 4 elements: [FUT, CASH, PE, CE]")

        defaults = {"PE": 0.05, "CE": 0.05}
        offsets = {**defaults, **(otm_offsets or {})}

        mapping = [
            ("FUT",  0.0),
            ("CASH", 0.0),
            ("PE",   offsets["PE"]),
            ("CE",   offsets["CE"]),
        ]

        legs: List[Leg] = []
        for direction, (instrument, otm) in zip(vector, mapping):
            if direction == 0:
                continue
            legs.append(Leg(instrument=instrument, direction=direction, otm_offset=otm))

        return cls(name=name, legs=legs)


# ═══════════════════════════════════════════════════════════════════════════
# Strategies — FnO based
# ═══════════════════════════════════════════════════════════════════════════

LONG_COLLAR = Strategy(
    name="long_collar",
    legs=[
        Leg("FUT", +1, 0.0),    # Buy futures
        Leg("PE",  +1, 0.05),   # Buy 5 % OTM put  (protection)
        Leg("CE",  -1, 0.05),   # Sell 5 % OTM call (income)
    ],
)

SHORT_COLLAR = Strategy(
    name="short_collar",
    legs=[
        Leg("FUT", -1, 0.0),    # Sell futures
        Leg("CE",  +1, 0.05),   # Buy 5 % OTM call (protection)
        Leg("PE",  -1, 0.05),   # Sell 5 % OTM put (income)
    ],
)

NAKED_LONG = Strategy(
    name="naked_long",
    legs=[Leg("FUT", +1, 0.0)],
)

NAKED_SHORT = Strategy(
    name="naked_short",
    legs=[Leg("FUT", -1, 0.0)],
)


# ═══════════════════════════════════════════════════════════════════════════
# Strategies — Cash (equity) based
# ═══════════════════════════════════════════════════════════════════════════

CASH_LONG = Strategy(
    name="cash_long",
    legs=[Leg("CASH", +1, 0.0)],
)

CASH_SHORT = Strategy(
    name="cash_short",
    legs=[Leg("CASH", -1, 0.0)],
)

CASH_COLLAR_LONG = Strategy(
    name="cash_collar_long",
    legs=[
        Leg("CASH", +1, 0.0),   # Buy equity
        Leg("PE",   +1, 0.05),  # Buy 5 % OTM put  (protection)
        Leg("CE",   -1, 0.05),  # Sell 5 % OTM call (income)
    ],
)

CASH_COLLAR_SHORT = Strategy(
    name="cash_collar_short",
    legs=[
        Leg("CASH", -1, 0.0),   # Short-sell equity
        Leg("CE",   +1, 0.05),  # Buy 5 % OTM call (protection)
        Leg("PE",   -1, 0.05),  # Sell 5 % OTM put (income)
    ],
)