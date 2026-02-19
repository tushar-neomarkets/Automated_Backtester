"""
Portfolio manager.

Tracks cash balance, long/short positions, and pending re-entries.
Provides methods to enter, exit, and mark-to-market positions with
the same cash-accounting logic as the monolith.

Supports mixed strategies: FUT, CASH, CE, PE in any combination.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

from backtest.config import BacktestConfig
from backtest.instruments.leg import Leg, LegPosition
from backtest.instruments.strategy import Strategy
from backtest.execution.costs import BaseCostModel
from backtest.execution.slippage import BaseSlippage
from backtest.execution.sizing import compute_quantity
from backtest.data.fno_fetcher import get_option_price, select_strike
from backtest.portfolio.position import Position


class Portfolio:
    """
    Portfolio state: cash balance, active positions, pending re-entries.

    Parameters
    ----------
    initial_capital : starting cash
    cost_model      : transaction-cost calculator
    slippage_model  : slippage calculator
    cfg             : global backtest config (for trade timestamps, OTM offsets)
    """

    def __init__(
        self,
        initial_capital: float,
        cost_model: BaseCostModel,
        slippage_model: BaseSlippage,
        cfg: BacktestConfig,
    ):
        self.cash: float = initial_capital
        self.cost_model = cost_model
        self.slippage_model = slippage_model
        self.cfg = cfg

        self.long_positions: Dict[str, Position] = {}
        self.short_positions: Dict[str, Position] = {}
        self.pending_reentry: Dict[str, Dict[str, Any]] = {}

        self.total_transaction_costs: float = 0.0
        self.cumulative_realized_pnl: float = 0.0

    # ── Accessors ───────────────────────────────────────────────────────
    @property
    def all_held_tickers(self) -> List[str]:
        return list(self.long_positions.keys()) + list(
            self.short_positions.keys()
        )

    def get_position(self, ticker: str) -> Optional[Position]:
        return self.long_positions.get(ticker) or self.short_positions.get(
            ticker
        )

    def get_label_groups(self, tickers: List[str]) -> Dict[str, List[str]]:
        """Group tickers by their contract-expiry label for batched FnO fetches."""
        groups: Dict[str, List[str]] = {}
        for t in tickers:
            pos = self.get_position(t)
            lbl = pos.contract_label if pos else "cm"
            if lbl == "none":
                continue  # cash-only positions don't need FnO grouping
            groups.setdefault(lbl, []).append(t)
        return groups

    def get_tickers_needing_fno(self) -> List[str]:
        """Return tickers whose positions have FnO legs (FUT or options)."""
        return [
            t
            for t in self.all_held_tickers
            if self.get_position(t).has_expiry_legs
        ]

    def get_tickers_needing_cash(self) -> List[str]:
        """Return tickers whose positions have a CASH leg."""
        return [
            t
            for t in self.all_held_tickers
            if self.get_position(t).has_cash_leg
        ]

    # ═══════════════════════════════════════════════════════════════════
    # ENTRY
    # ═══════════════════════════════════════════════════════════════════

    def build_and_enter(
        self,
        ticker: str,
        strategy: Strategy,
        fno_data: Optional[Dict[str, pd.DataFrame]],
        allocation: float,
        current_date: pd.Timestamp,
        regime: str,
        contract_label: str,
        cash_price: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Construct legs from market data, size the position, and enter it.

        Parameters
        ----------
        ticker         : NSE symbol
        strategy       : Strategy template defining the legs
        fno_data       : ``{'futures_data': df, 'options_data': df}`` or None
        allocation     : capital allocated to this position
        current_date   : entry date
        regime         : ``'BULLISH'`` or ``'BEARISH'``
        contract_label : ``'cm'``, ``'nm'``, or ``'none'`` (cash-only)
        cash_price     : equity close price (required if strategy has CASH leg)

        Returns a trade-log dict on success, or ``None`` if entry fails.
        """
        # ── Resolve futures price (if strategy has FUT leg) ─────────────
        futures_price: Optional[float] = None
        if strategy.futures_leg is not None and fno_data is not None:
            fut_df = fno_data.get("futures_data")
            if fut_df is not None and not fut_df.empty:
                fut_row = fut_df[
                    fut_df["timestamp"].dt.time == self.cfg.trade_time_entry
                ]
                if not fut_row.empty:
                    fp = float(fut_row.iloc[0]["close"])
                    if fp > 0:
                        futures_price = fp

        # ── Determine anchor price (for sizing + OTM reference) ─────────
        #    Priority: FUT > CASH.  At least one must be available.
        anchor_price = futures_price or cash_price
        if anchor_price is None or anchor_price <= 0:
            return None

        # ── OTM reference price for option legs ─────────────────────────
        #    Options are struck relative to futures if available, else cash.
        otm_ref_price = futures_price if futures_price is not None else cash_price

        # ── Compute quantity ────────────────────────────────────────────
        txn_cost_est = self.cost_model.calculate(anchor_price, 1) * (
            allocation / anchor_price
        )
        quantity = compute_quantity(allocation, anchor_price, txn_cost_est)
        if quantity <= 0:
            return None

        # ── Build each leg ──────────────────────────────────────────────
        opt_data = (
            fno_data.get("options_data")
            if fno_data is not None
            else None
        )
        filled_legs = self._build_legs(
            strategy, futures_price, cash_price, otm_ref_price, opt_data
        )
        if filled_legs is None:
            return None

        # ── Create position ─────────────────────────────────────────────
        pos = Position(
            ticker=ticker,
            side=strategy.side,
            quantity=quantity,
            entry_date=current_date,
            regime=regime,
            contract_label=contract_label,
            legs=filled_legs,
        )

        # ── Cash accounting ─────────────────────────────────────────────
        txn_cost = self.cost_model.calculate(anchor_price, quantity)
        self.cash -= pos.entry_value + txn_cost
        self.total_transaction_costs += txn_cost

        # ── Store ───────────────────────────────────────────────────────
        if strategy.side == "long":
            self.long_positions[ticker] = pos
        else:
            self.short_positions[ticker] = pos

        # ── Trade log ───────────────────────────────────────────────────
        trade_type = f"{strategy.side.upper()}_ENTRY"
        return pos.to_entry_log(current_date, txn_cost, trade_type)

    def _build_legs(
        self,
        strategy: Strategy,
        futures_price: Optional[float],
        cash_price: Optional[float],
        otm_ref_price: Optional[float],
        opt_data: Optional[pd.DataFrame],
    ) -> Optional[List[LegPosition]]:
        """
        Build filled LegPosition objects for each leg in the strategy.

        Returns None if a required price is missing for a primary leg.
        """
        filled: List[LegPosition] = []

        for leg in strategy.legs:
            if leg.is_futures:
                if futures_price is None:
                    return None  # can't fill a FUT leg without price
                filled.append(
                    LegPosition(leg=leg, entry_price=futures_price)
                )

            elif leg.is_cash:
                if cash_price is None:
                    return None  # can't fill a CASH leg without price
                filled.append(
                    LegPosition(leg=leg, entry_price=cash_price)
                )

            elif leg.is_option:
                if opt_data is not None and not opt_data.empty and otm_ref_price:
                    strike, premium = select_strike(
                        opt_data,
                        otm_ref_price,
                        leg.option_type,
                        leg.otm_offset,
                        self.cfg.trade_time_entry,
                    )
                    filled.append(
                        LegPosition(
                            leg=leg, entry_price=premium, strike=strike
                        )
                    )
                else:
                    # Option data missing — add a dummy leg
                    filled.append(
                        LegPosition(leg=leg, entry_price=0.0, strike=np.nan)
                    )

        return filled

    # ═══════════════════════════════════════════════════════════════════
    # EXIT
    # ═══════════════════════════════════════════════════════════════════

    def exit_position(
        self,
        ticker: str,
        fno_data: Optional[Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        regime: str,
        reason: str = "EXPIRY_SETTLEMENT",
        is_actual_expiry: bool = False,
        cash_price: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """
        Close a position and return (trade_log_dict, net_pnl).

        Parameters
        ----------
        fno_data   : FnO market data (can be None for cash-only positions)
        cash_price : current cash equity price (needed if position has CASH leg)

        Returns (None, 0.0) if essential data is missing.
        """
        pos = self.get_position(ticker)
        if pos is None:
            return None, 0.0

        # ── Resolve current futures price ───────────────────────────────
        settlement_price_fut: Optional[float] = None
        opt_data = pd.DataFrame()

        if pos.has_futures_leg and fno_data is not None:
            fut_df = fno_data.get("futures_data")
            if fut_df is not None and not fut_df.empty:
                fut_row = fut_df[
                    fut_df["timestamp"].dt.time == self.cfg.trade_time_exit
                ]
                if not fut_row.empty:
                    settlement_price_fut = float(fut_row.iloc[0]["close"])
            opt_data = fno_data.get("options_data", pd.DataFrame())

        # Determine the "settlement price" for reporting (anchor)
        settlement_price = settlement_price_fut or cash_price
        if settlement_price is None:
            # Can't exit without any price
            return None, 0.0

        # ── Build exit-price dict ───────────────────────────────────────
        exit_prices: Dict[str, float] = {}

        if settlement_price_fut is not None:
            exit_prices["FUT"] = settlement_price_fut

        if cash_price is not None and pos.has_cash_leg:
            exit_prices["CASH"] = cash_price

        # OTM reference for option intrinsic fallback
        otm_ref = settlement_price_fut if settlement_price_fut is not None else cash_price

        for lp in pos.legs:
            if lp.leg.is_option and pd.notna(lp.strike) and otm_ref is not None:
                exit_prices[lp.leg.instrument] = get_option_price(
                    opt_data,
                    lp.strike,
                    lp.leg.option_type,
                    otm_ref,
                    self.cfg.trade_time_exit,
                )

        # ── P&L ────────────────────────────────────────────────────────
        leg_pnls = pos.calc_leg_pnls(exit_prices)
        gross_pnl = sum(leg_pnls.values())
        txn_cost = self.cost_model.calculate(
            settlement_price, pos.quantity
        )
        net_pnl = gross_pnl - txn_cost

        # ── Cash accounting ─────────────────────────────────────────────
        self.cash += pos.entry_value + net_pnl
        self.total_transaction_costs += txn_cost
        self.cumulative_realized_pnl += net_pnl

        # ── Remove from portfolio ───────────────────────────────────────
        if pos.side == "long":
            del self.long_positions[ticker]
        else:
            del self.short_positions[ticker]

        # ── Trade log ───────────────────────────────────────────────────
        log = pos.to_exit_log(
            date=current_date,
            settlement_price=settlement_price,
            leg_pnls=leg_pnls,
            gross_pnl=gross_pnl,
            txn_cost=txn_cost,
            net_pnl=net_pnl,
            regime_now=regime,
            reason=reason,
        )
        return log, net_pnl

    def exit_all(
        self,
        fno_data: Dict[str, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        regime: str,
        reason: str = "EXPIRY_SETTLEMENT",
        is_actual_expiry: bool = False,
        cash_prices: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Close every position in the portfolio.

        Parameters
        ----------
        fno_data    : ``{ticker: {'futures_data': df, 'options_data': df}}``
        cash_prices : ``{ticker: current_cash_price}`` for CASH legs

        Returns (list_of_trade_logs, total_daily_realized_pnl).
        """
        logs: List[Dict[str, Any]] = []
        total_pnl = 0.0
        cash_prices = cash_prices or {}

        for ticker in list(self.long_positions.keys()) + list(
            self.short_positions.keys()
        ):
            ticker_fno = fno_data.get(ticker) if ticker in fno_data else None
            ticker_cash = cash_prices.get(ticker)

            # Skip if we have neither price source
            if ticker_fno is None and ticker_cash is None:
                continue

            log, pnl = self.exit_position(
                ticker,
                ticker_fno,
                current_date,
                regime,
                reason=reason,
                is_actual_expiry=is_actual_expiry,
                cash_price=ticker_cash,
            )
            if log:
                logs.append(log)
                total_pnl += pnl

        return logs, total_pnl

    # ═══════════════════════════════════════════════════════════════════
    # MARK-TO-MARKET
    # ═══════════════════════════════════════════════════════════════════

    def mark_to_market(
        self,
        fno_data: Dict[str, Dict[str, pd.DataFrame]],
        is_rebalance_day: bool,
        cash_prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Compute daily NAV and per-side breakdown.

        On rebalance days, uses entry prices (unrealised = 0).
        On other days, fetches current market prices.

        Parameters
        ----------
        fno_data    : ``{ticker: {'futures_data': df, 'options_data': df}}``
        cash_prices : ``{ticker: current_cash_price}`` for CASH legs

        Returns a dict with all the fields needed for daily_pnl and
        mtm_summary output rows.
        """
        cash_prices = cash_prices or {}

        long_position_value = 0.0
        long_put_value = 0.0
        long_call_value = 0.0
        long_unrealized_pnl = 0.0

        short_position_value = 0.0
        short_unrealized_pnl = 0.0

        if is_rebalance_day:
            # ── Entry prices only (just entered) ────────────────────────
            for pos in self.long_positions.values():
                long_position_value += pos.quantity * pos.anchor_entry_price
                long_put_value += pos.quantity * pos.put_premium
                long_call_value += pos.quantity * pos.call_premium
            for pos in self.short_positions.values():
                short_position_value += pos.entry_value
        else:
            # ── Long positions ──────────────────────────────────────────
            for ticker, pos in self.long_positions.items():
                qty = pos.quantity
                cur_anchor = self._resolve_mtm_anchor(
                    pos, ticker, fno_data, cash_prices
                )

                if cur_anchor is None:
                    # Fall back to entry prices
                    long_position_value += qty * pos.anchor_entry_price
                    long_put_value += qty * pos.put_premium
                    long_call_value += qty * pos.call_premium
                    continue

                cur_anchor_price, opt_data_for_mtm = cur_anchor

                long_position_value += qty * cur_anchor_price
                long_unrealized_pnl += qty * (
                    cur_anchor_price - pos.anchor_entry_price
                )

                # Put leg
                cur_put = 0.0
                if pos.put_leg and pd.notna(pos.put_strike):
                    cur_put = get_option_price(
                        opt_data_for_mtm,
                        pos.put_strike,
                        "PE",
                        cur_anchor_price,
                        self.cfg.trade_time_mtm,
                    )
                    long_unrealized_pnl += pos.put_leg.calc_pnl(cur_put, qty)
                long_put_value += qty * cur_put

                # Call leg
                cur_call = 0.0
                if pos.call_leg and pd.notna(pos.call_strike):
                    cur_call = get_option_price(
                        opt_data_for_mtm,
                        pos.call_strike,
                        "CE",
                        cur_anchor_price,
                        self.cfg.trade_time_mtm,
                    )
                    long_unrealized_pnl += pos.call_leg.calc_pnl(
                        cur_call, qty
                    )
                long_call_value += qty * cur_call

            # ── Short positions ─────────────────────────────────────────
            for ticker, pos in self.short_positions.items():
                qty = pos.quantity
                short_position_value += pos.entry_value

                cur_anchor = self._resolve_mtm_anchor(
                    pos, ticker, fno_data, cash_prices
                )
                if cur_anchor is None:
                    continue

                cur_anchor_price, opt_data_for_mtm = cur_anchor

                # Primary leg P&L (FUT or CASH)
                for lp in pos.legs:
                    if lp.leg.is_futures or lp.leg.is_cash:
                        short_unrealized_pnl += lp.calc_pnl(
                            cur_anchor_price, qty
                        )

                # Call leg (long call for short side)
                if pos.call_leg and pd.notna(pos.call_strike):
                    cur_call = get_option_price(
                        opt_data_for_mtm,
                        pos.call_strike,
                        "CE",
                        cur_anchor_price,
                        self.cfg.trade_time_mtm,
                    )
                    short_unrealized_pnl += pos.call_leg.calc_pnl(
                        cur_call, qty
                    )

                # Put leg (short put for short side)
                if pos.put_leg and pd.notna(pos.put_strike):
                    cur_put = get_option_price(
                        opt_data_for_mtm,
                        pos.put_strike,
                        "PE",
                        cur_anchor_price,
                        self.cfg.trade_time_mtm,
                    )
                    short_unrealized_pnl += pos.put_leg.calc_pnl(
                        cur_put, qty
                    )

        # ── Total NAV (same formula as monolith) ────────────────────────
        total_value = (
            self.cash
            + long_position_value
            + long_put_value
            - long_call_value
            + short_position_value
            + short_unrealized_pnl
        )

        return {
            "cash": self.cash,
            "long_position_value": long_position_value,
            "long_put_value": long_put_value,
            "long_call_value": long_call_value,
            "short_position_value": short_position_value,
            "total_value": total_value,
            "long_unrealized_pnl": long_unrealized_pnl,
            "short_unrealized_pnl": short_unrealized_pnl,
        }

    def _resolve_mtm_anchor(
        self,
        pos: Position,
        ticker: str,
        fno_data: Dict[str, Dict[str, pd.DataFrame]],
        cash_prices: Dict[str, float],
    ) -> Optional[Tuple[float, pd.DataFrame]]:
        """
        Resolve the current anchor price and options data for MTM.

        Returns ``(anchor_price, opt_data)`` or None if no data available.
        The anchor price comes from FUT if the position has a futures leg,
        otherwise from CASH.  Options data is from FnO fetch (may be empty).
        """
        opt_data = pd.DataFrame()

        # Try FUT first
        if pos.has_futures_leg and ticker in fno_data:
            fno = fno_data[ticker]
            fut_df = fno.get("futures_data")
            if fut_df is not None and not fut_df.empty:
                fut_row = fut_df[
                    fut_df["timestamp"].dt.time == self.cfg.trade_time_mtm
                ]
                if not fut_row.empty:
                    return (
                        float(fut_row.iloc[0]["close"]),
                        fno.get("options_data", pd.DataFrame()),
                    )

        # Try CASH
        if pos.has_cash_leg and ticker in cash_prices:
            # For cash-with-options strategies, we still need options data
            if ticker in fno_data:
                opt_data = fno_data[ticker].get(
                    "options_data", pd.DataFrame()
                )
            return (cash_prices[ticker], opt_data)

        return None

    # ═══════════════════════════════════════════════════════════════════
    # CONTRACT LABEL ROLLOVER
    # ═══════════════════════════════════════════════════════════════════

    def rollover_labels(self) -> None:
        """After a monthly expiry crossing, advance nm → cm labels."""
        from backtest.instruments.contract_manager import ContractManager

        for pos in list(self.long_positions.values()) + list(
            self.short_positions.values()
        ):
            if pos.has_expiry_legs:
                pos.contract_label = ContractManager.rollover_label(
                    pos.contract_label
                )