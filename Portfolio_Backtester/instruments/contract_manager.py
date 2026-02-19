"""
Contract-expiry cycle management.

Responsibilities:
  • Decide which contract cycle to enter (``cm`` vs ``nm``) given the
    rebalance frequency and proximity to the next monthly expiry.
  • Relabel positions after a monthly expiry crossing (``nm`` → ``cm``).
  • Support both frequency-based and custom-date rebalancing.
"""

from __future__ import annotations

from typing import List, Optional
import pandas as pd


class ContractManager:
    """
    Resolves contract-expiry cycles and handles rollover labelling.

    Parameters
    ----------
    raw_expiry_dates : sorted list of monthly expiry Timestamps
    all_dates        : sorted list of *all* trading-day Timestamps
    """

    def __init__(
        self,
        raw_expiry_dates: List[pd.Timestamp],
        all_dates: List[pd.Timestamp],
    ):
        self.raw_expiry_dates = raw_expiry_dates
        self.all_dates = all_dates
        self.monthly_expiry_set = set(raw_expiry_dates)

    # ─────────────────────────────────────────────────────────────────────
    def resolve_entry_cycle(
        self,
        current_date: pd.Timestamp,
        rebalance_freq: Optional[int] = None,
        next_rebalance_date: Optional[pd.Timestamp] = None,
    ) -> str:
        """
        Decide ``'cm'`` vs ``'nm'`` for new entries.

        If the current-month futures expire within the expected holding
        window, return ``'nm'`` to avoid entering a contract that will
        expire before the next rebalance.

        The holding window is determined by:
          1. ``next_rebalance_date`` — exact gap (for custom-date mode).
          2. ``rebalance_freq`` — estimated gap (for frequency mode).
          3. Falls back to ``'cm'`` if neither is given.
          
        """
        ts = pd.Timestamp(current_date)

        # Determine expected holding period in trading days
        if next_rebalance_date is not None:
            holding_days = sum(
                1 for d in self.all_dates if ts <= d < next_rebalance_date
            )
        elif rebalance_freq is not None:
            holding_days = rebalance_freq
        else:
            return "cm"

        # Find the next monthly expiry ≥ today
        next_expiry: Optional[pd.Timestamp] = None
        for d in self.raw_expiry_dates:
            if d >= ts:
                next_expiry = d
                break

        if next_expiry is None:
            return "cm"

        # Count trading days from today up to (but not including) expiry
        td_to_exp = sum(1 for d in self.all_dates if ts <= d < next_expiry)

        return "nm" if td_to_exp <= holding_days else "cm"

    # ─────────────────────────────────────────────────────────────────────
    def should_rollover(self, previous_date: pd.Timestamp) -> bool:
        """
        Return ``True`` if *previous_date* was a monthly expiry,
        meaning any ``'nm'`` positions should be relabelled to ``'cm'``.
        """
        return pd.Timestamp(previous_date) in self.monthly_expiry_set

    @staticmethod
    def rollover_label(current_label: str) -> str:
        """
        Advance a contract label by one step after an expiry crossing.

        ``'nm'`` → ``'cm'``  (what was next-month is now current-month)
        ``'fm'`` → ``'nm'``  (far-month becomes next-month)
        ``'cm'`` stays ``'cm'`` (no change)
        """
        transitions = {"nm": "cm", "fm": "nm"}
        return transitions.get(current_label, current_label)