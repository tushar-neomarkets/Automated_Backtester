"""
Trade manager — the book-keeper for open and closed trades.

Adapted for signal-based, per-trade tracking:
  • ``enter_trade``   — build legs from market data, open a trade
  • ``exit_trade``    — close all legs, record P&L
  • ``mark_to_market``— reprice every open trade
  • ``find_open_trades`` — query by ticker / direction

Key differences from Portfolio:
  • No cash ledger (trades are independent)
  • Supports overlapping trades on the same ticker
  • Per-trade quantity from weight × capital / price
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd

from backtest.signal_bt.config import SignalBacktestConfig
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.trade import Trade, TradeLeg
from backtest.signal_bt.costs import Leg, BaseCostModel, compute_quantity


class TradeManager:
    """
    Manages the book of open and closed trades.

    Parameters
    ----------
    cfg          : fixed backtest config
    data_fetcher : unified data layer
    cost_model   : transaction-cost calculator
    """

    def __init__(
        self,
        cfg: SignalBacktestConfig,
        data_fetcher: SignalDataFetcher,
        cost_model: BaseCostModel,
    ):
        self.cfg = cfg
        self.data = data_fetcher
        self.cost_model = cost_model

        self.open_trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self.total_transaction_costs: float = 0.0
        self._next_id: int = 1

    # ═══════════════════════════════════════════════════════════════════
    # ENTER
    # ═══════════════════════════════════════════════════════════════════

    def enter_trade(
        self,
        signal_row: pd.Series,
        exec_time: pd.Timestamp,
        signal_time: pd.Timestamp,
    ) -> Optional[Trade]:
        """
        Build legs from market data at *exec_time* and open a trade.

        Steps (mirrors Portfolio.build_and_enter):
        1. Determine direction from signal
        2. Determine instrument + expiry + strike from signal row
        3. Fetch price at exec_time (with greeks)
        4. For options: resolve strike (explicit or OTM%)
        5. Compute quantity from weight × capital / price
        6. Build TradeLeg(s) and Trade
        7. Add to open_trades
        """
        ticker = signal_row["ticker"]
        instrument = signal_row.get("instrument", "FUT")
        expiry = signal_row.get("expiry", self.cfg.default_expiry)
        weight = float(signal_row.get("weight", 1.0))
        explicit_strike = signal_row.get("strike", np.nan)

        # Direction
        if signal_row.get("entry_long", 0) == 1:
            direction = +1
        elif signal_row.get("entry_short", 0) == 1:
            direction = -1
        else:
            return None

        # ── Build leg(s) ──────────────────────────────────────────────
        legs: List[TradeLeg] = []
        ref_price = None  # futures/cash price for OTM calculation

        if instrument in ("FUT", "CASH"):
            kind = "futures" if instrument == "FUT" else "cash"
            result = self.data.get_price_at(
                ticker, exec_time, kind=kind, expiry=expiry,
            )
            if result is None:
                print(f"    No {instrument} data for {ticker} at {exec_time}")
                return None

            ref_price = result["close"]
            leg = Leg(instrument=instrument, direction=direction, otm_offset=0.0)
            legs.append(TradeLeg(
                leg=leg,
                entry_price=ref_price,
                entry_timestamp=exec_time,
                strike=np.nan,
                expiry_date=result.get("expiry_date"),
                expiry_label=expiry,
                entry_greeks=self._extract_greeks(result),
            ))

        elif instrument in ("CE", "PE"):
            # Need a reference price for OTM calculation
            ref_result = self.data.get_price_at(
                ticker, exec_time, kind="futures", expiry=expiry,
            )
            if ref_result is not None:
                ref_price = ref_result["close"]
            else:
                print(f"    No futures ref price for {ticker} at {exec_time}")

            # Resolve strike
            strike = explicit_strike
            otm_pct = self.cfg.default_otm_pct
            if pd.isna(strike):
                if ref_price is None:
                    print(f"    No ref price for OTM calc {ticker} at {exec_time}")
                    return None
                print(f"    OTM resolve: {instrument} @ {otm_pct*100}% OTM, ref={ref_price:.2f}")
                result = self.data.get_option_at(
                    ticker, exec_time,
                    option_type=instrument,
                    otm_pct=otm_pct,
                    ref_price=ref_price,
                    expiry=expiry,
                )
            else:
                print(f"    Strike resolve: {instrument} @ strike={strike}, ref={ref_price}")
                result = self.data.get_option_at(
                    ticker, exec_time,
                    option_type=instrument,
                    strike=float(strike),
                    ref_price=ref_price,
                    expiry=expiry,
                )

            if result is None:
                print(f"    No option data for {ticker} {instrument} at {exec_time}")
                return None

            actual_strike = result.get("strike", strike)
            print(f"    Option found: {instrument} strike={actual_strike} price={result['close']:.2f}")
            leg = Leg(instrument=instrument, direction=direction, otm_offset=otm_pct)
            legs.append(TradeLeg(
                leg=leg,
                entry_price=result["close"],
                entry_timestamp=exec_time,
                strike=actual_strike,
                expiry_date=result.get("expiry_date"),
                expiry_label=expiry,
                entry_greeks=self._extract_greeks(result),
            ))

        if not legs:
            return None

        # ── Sizing ────────────────────────────────────────────────────
        anchor_price = legs[0].entry_price
        allocation = weight * self.cfg.initial_capital
        txn_est = self.cost_model.calculate(anchor_price, 1)
        quantity = compute_quantity(allocation, anchor_price, txn_est)
        if quantity <= 0:
            return None

        # ── Transaction cost ──────────────────────────────────────────
        txn_cost = self.cost_model.calculate(anchor_price, quantity)
        self.total_transaction_costs += txn_cost

        # ── Build Trade ───────────────────────────────────────────────
        trade = Trade(
            trade_id=self._next_id,
            ticker=ticker,
            direction=direction,
            quantity=quantity,
            weight=weight,
            entry_signal_time=signal_time,
            entry_exec_time=exec_time,
            legs=legs,
            status="OPEN",
        )
        self._next_id += 1
        self.open_trades.append(trade)
        return trade

    # ═══════════════════════════════════════════════════════════════════
    # EXIT
    # ═══════════════════════════════════════════════════════════════════

    def exit_trade(
        self,
        trade: Trade,
        exec_time: pd.Timestamp,
        signal_time: pd.Timestamp = None,
        reason: str = "SIGNAL_EXIT",
    ) -> Trade:
        """
        Close all legs of *trade* at exec_time prices.

        Mirrors Portfolio.exit_position:
        1. Fetch exit prices for each leg
        2. Populate exit_greeks
        3. Compute P&L
        4. Move from open_trades → closed_trades
        """
        for lg in trade.legs:
            inst = lg.leg.instrument

            if inst in ("FUT", "CASH"):
                kind = "futures" if inst == "FUT" else "cash"
                result = self.data.get_price_at(
                    trade.ticker, exec_time, kind=kind, expiry=lg.expiry_label,
                )
                # Contract cascade if expiry mismatch
                if result is None and inst == "FUT" and lg.expiry_date is not None:
                    result = self.data.find_contract_match(
                        trade.ticker, exec_time, lg.expiry_date, kind="futures",
                    )
                if result:
                    lg.exit_price = result["close"]
                    lg.exit_greeks = self._extract_greeks(result)
                else:
                    lg.exit_price = lg.entry_price  # fallback: flat

            elif inst in ("CE", "PE"):
                # Get a reference price for intrinsic fallback
                ref_result = self.data.get_price_at(
                    trade.ticker, exec_time, kind="futures", expiry=lg.expiry_label,
                )
                ref_price = ref_result["close"] if ref_result else None

                result = self.data.get_option_at(
                    trade.ticker, exec_time,
                    option_type=inst,
                    strike=lg.strike,
                    ref_price=ref_price,
                    expiry=lg.expiry_label,
                )
                if result:
                    lg.exit_price = result["close"]
                    lg.exit_greeks = self._extract_greeks(result)
                else:
                    # Intrinsic fallback
                    if ref_price is not None:
                        if inst == "PE":
                            lg.exit_price = max(lg.strike - ref_price, 0.05)
                        else:
                            lg.exit_price = max(ref_price - lg.strike, 0.05)
                    else:
                        lg.exit_price = lg.entry_price

            lg.exit_timestamp = exec_time

        # ── P&L ───────────────────────────────────────────────────────
        exit_prices = {
            lg.leg.instrument: lg.exit_price for lg in trade.legs
        }
        leg_pnls = trade.calc_leg_pnls(exit_prices)
        gross_pnl = sum(leg_pnls.values())

        txn_cost = self.cost_model.calculate(
            trade.anchor_entry_price, trade.quantity
        )
        self.total_transaction_costs += txn_cost
        net_pnl = gross_pnl - txn_cost

        # ── Update trade state ────────────────────────────────────────
        trade.exit_signal_time = signal_time or exec_time
        trade.exit_exec_time = exec_time
        trade.exit_reason = reason
        trade.status = "CLOSED"

        if trade in self.open_trades:
            self.open_trades.remove(trade)
        self.closed_trades.append(trade)

        return trade

    # ═══════════════════════════════════════════════════════════════════
    # QUERY
    # ═══════════════════════════════════════════════════════════════════

    def find_open_trades(
        self,
        ticker: str,
        direction: int = None,
        instrument: str = None,
    ) -> List[Trade]:
        """Find open trades matching ticker and optionally direction/instrument."""
        results = [t for t in self.open_trades if t.ticker == ticker]
        if direction is not None:
            results = [t for t in results if t.direction == direction]
        if instrument is not None:
            results = [
                t for t in results
                if any(lg.leg.instrument == instrument for lg in t.legs)
            ]
        return results

    # ═══════════════════════════════════════════════════════════════════
    # MARK-TO-MARKET
    # ═══════════════════════════════════════════════════════════════════

    def mark_to_market(
        self, timestamp: pd.Timestamp
    ) -> List[Dict[str, Any]]:
        """
        Reprice every open trade at *timestamp*.

        Returns list of per-trade MTM dicts.
        """
        snapshots: List[Dict[str, Any]] = []

        for trade in self.open_trades:
            current_prices: Dict[str, float] = {}

            for lg in trade.legs:
                inst = lg.leg.instrument

                if inst in ("FUT", "CASH"):
                    kind = "futures" if inst == "FUT" else "cash"
                    result = self.data.get_price_at(
                        trade.ticker, timestamp, kind=kind, expiry=lg.expiry_label,
                    )
                    if result is None and inst == "FUT" and lg.expiry_date is not None:
                        result = self.data.find_contract_match(
                            trade.ticker, timestamp, lg.expiry_date,
                        )
                    if result:
                        current_prices[inst] = result["close"]
                    else:
                        current_prices[inst] = lg.entry_price

                elif inst in ("CE", "PE"):
                    ref = current_prices.get("FUT", lg.entry_price)
                    result = self.data.get_option_at(
                        trade.ticker, timestamp,
                        option_type=inst,
                        strike=lg.strike,
                        ref_price=ref,
                        expiry=lg.expiry_label,
                    )
                    if result:
                        current_prices[inst] = result["close"]
                    else:
                        current_prices[inst] = lg.entry_price

            unrealised = trade.calc_unrealised_pnl(current_prices)
            snapshots.append({
                "trade_id": trade.trade_id,
                "ticker": trade.ticker,
                "direction": trade.direction,
                "quantity": trade.quantity,
                "unrealised_pnl": unrealised,
                "current_prices": current_prices,
            })

        return snapshots

    # ═══════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _extract_greeks(result: Dict) -> Dict[str, Any]:
        """Pull greek fields from a data_fetcher result dict."""
        return {
            g: result.get(g)
            for g in ["iv", "delta", "gamma", "theta", "vega",
                       "forward", "ttm", "volume", "oi"]
        }