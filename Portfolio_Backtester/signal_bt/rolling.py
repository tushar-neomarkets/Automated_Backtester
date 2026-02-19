"""
Futures contract rolling — TTM-based continuous rolling.

Mirrors ``instruments/contract_manager.py`` from the portfolio backtester
but uses a different trigger: instead of rolling after expiry day passes,
we roll when TTM drops below a configurable threshold (in calendar days).

Rule:
    If a FUT leg's TTM < ``cfg.fut_roll_ttm_days``:
      1. Close the current-month leg at current price
      2. Open the next-month leg at current price
      3. The trade continues with the new leg
"""

from __future__ import annotations

from typing import Dict, List, Any, Optional

import pandas as pd

from backtest.signal_bt.config import SignalBacktestConfig
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.trade import Trade, TradeLeg
from backtest.instruments.leg import Leg


ROLL_MAP = {"cm": "nm", "nm": "fm", "cw": "nw"}


class FuturesRoller:
    """
    Handles TTM-based futures rolling for open trades.

    Parameters
    ----------
    cfg          : backtest config (contains ``fut_roll_ttm_days``)
    data_fetcher : unified data layer
    """

    def __init__(
        self,
        cfg: SignalBacktestConfig,
        data_fetcher: SignalDataFetcher,
    ):
        self.cfg = cfg
        self.data = data_fetcher

    # ── Public ────────────────────────────────────────────────────────

    def check_and_roll(
        self,
        open_trades: List[Trade],
        timestamp: pd.Timestamp,
    ) -> List[Dict[str, Any]]:
        """
        Check all open trades for FUT legs needing a roll.

        Returns a list of roll-log entries.
        """
        roll_log: List[Dict[str, Any]] = []

        for trade in open_trades:
            for i, lg in enumerate(trade.legs):
                if not lg.leg.is_futures:
                    continue
                if lg.rolled:
                    continue

                if self._should_roll(trade.ticker, lg, timestamp):
                    entry = self._execute_roll(trade, i, timestamp)
                    if entry:
                        roll_log.append(entry)

        return roll_log

    # ── Internal ──────────────────────────────────────────────────────

    def _should_roll(
        self,
        ticker: str,
        leg: TradeLeg,
        timestamp: pd.Timestamp,
    ) -> bool:
        """Check if a FUT leg's TTM is below the rolling threshold."""
        result = self.data.get_price_at(
            ticker, timestamp, kind="futures", expiry=leg.expiry_label,
        )
        if result is None:
            return False

        ttm = result.get("ttm")
        if ttm is None or pd.isna(ttm):
            return False

        # TTM is typically in years; convert to calendar days
        ttm_days = ttm * 365
        return ttm_days < self.cfg.fut_roll_ttm_days

    def _execute_roll(
        self,
        trade: Trade,
        leg_index: int,
        timestamp: pd.Timestamp,
    ) -> Optional[Dict[str, Any]]:
        """
        Roll a FUT leg from current expiry to next expiry.

        Steps:
        1. Fetch current-expiry price → this is the "close old leg" price
        2. Determine next expiry label
        3. Fetch next-expiry price → this is the "open new leg" price
        4. Update the TradeLeg in-place
        """
        old_leg = trade.legs[leg_index]
        old_label = old_leg.expiry_label
        new_label = ROLL_MAP.get(old_label)

        if new_label is None:
            print(f"    Cannot roll from {old_label} — no next expiry")
            return None

        # Price on old contract
        old_result = self.data.get_price_at(
            trade.ticker, timestamp, kind="futures", expiry=old_label,
        )
        if old_result is None:
            # Try contract match
            if old_leg.expiry_date:
                old_result = self.data.find_contract_match(
                    trade.ticker, timestamp, old_leg.expiry_date,
                )
        old_price = old_result["close"] if old_result else old_leg.entry_price

        # Price on new contract
        new_result = self.data.get_price_at(
            trade.ticker, timestamp, kind="futures", expiry=new_label,
        )
        if new_result is None:
            print(f"    No {new_label} futures for {trade.ticker} at {timestamp}")
            return None
        new_price = new_result["close"]

        # P&L on old leg segment
        pnl_on_old = old_leg.calc_pnl(old_price, trade.quantity)

        # Update leg in-place
        old_expiry_label_before = old_leg.expiry_label
        old_leg.rolled = True
        old_leg.rolled_from_expiry = old_expiry_label_before

        # Replace with new leg
        new_leg_def = Leg(
            instrument="FUT",
            direction=old_leg.leg.direction,
            otm_offset=0.0,
        )
        new_trade_leg = TradeLeg(
            leg=new_leg_def,
            entry_price=new_price,
            entry_timestamp=timestamp,
            expiry_date=new_result.get("expiry_date"),
            expiry_label=new_label,
            entry_greeks={
                g: new_result.get(g)
                for g in ["iv", "delta", "gamma", "theta", "vega",
                           "forward", "ttm", "volume", "oi"]
            },
        )
        trade.legs[leg_index] = new_trade_leg

        return {
            "trade_id": trade.trade_id,
            "ticker": trade.ticker,
            "timestamp": timestamp,
            "old_expiry_label": old_expiry_label_before,
            "new_expiry_label": new_label,
            "old_price": old_price,
            "new_price": new_price,
            "roll_spread": new_price - old_price,
            "pnl_on_old_leg": pnl_on_old,
        }
