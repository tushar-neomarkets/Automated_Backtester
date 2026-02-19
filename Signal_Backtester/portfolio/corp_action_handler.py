"""
Corporate-action handler for held positions.

On each non-rebalance trading day the engine calls
``check_and_handle()`` which:

1. Processes **pending re-entries** from the previous day's corp action.
2. Checks today's corporate actions against held positions:
   • **Small dividend** (< 2 % of price): skip for FUT positions;
     for CASH positions, credit dividend income without closing.
   • **Large dividend** (≥ 2 %): exit position → pending re-entry.
     CASH positions also receive dividend income on top of trade P&L.
   • **Bonus / Split**: exit position → pending re-entry.

Supports mixed strategies with FUT, CASH, CE, and PE legs.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional, TYPE_CHECKING

import numpy as np
import pandas as pd

from backtest.config import BacktestConfig
from backtest.instruments.strategy import Strategy
from backtest.data.fno_fetcher import FnOFetcher, get_option_price
from backtest.instruments.contract_manager import ContractManager
from backtest.portfolio.position import Position

if TYPE_CHECKING:
    from backtest.data.cash_fetcher import CashFetcher


class CorpActionHandler:
    """
    Stateless helper that operates on a ``Portfolio`` instance.

    Parameters
    ----------
    cfg              : global config
    corp_actions_df  : corporate-actions DataFrame (from ``load_corporate_actions``)
    fno_fetcher      : FnO data fetcher
    contract_mgr     : contract-manager instance
    long_strategy    : strategy template for long re-entries
    short_strategy   : strategy template for short re-entries
    cash_fetcher     : cash equity price fetcher (needed if strategies have CASH legs)
    """

    def __init__(
        self,
        cfg: BacktestConfig,
        corp_actions_df: pd.DataFrame,
        fno_fetcher: FnOFetcher,
        contract_mgr: ContractManager,
        long_strategy: Strategy,
        short_strategy: Strategy,
        cash_fetcher: Optional["CashFetcher"] = None,
    ):
        self.cfg = cfg
        self.corp_actions = corp_actions_df
        self.fno = fno_fetcher
        self.cash_fetcher = cash_fetcher
        self.contract_mgr = contract_mgr
        self.long_strategy = long_strategy
        self.short_strategy = short_strategy

    # ── Helper: get cash price for a ticker if needed ───────────────────
    def _get_cash_price(
        self, ticker: str, date: pd.Timestamp, trade_time=None
    ) -> Optional[float]:
        """Fetch cash equity price if cash_fetcher is available."""
        if self.cash_fetcher is None:
            return None
        if trade_time is None:
            trade_time = self.cfg.trade_time_entry
        return self.cash_fetcher.get_price(
            ticker, date, trade_time
        )

    # ═══════════════════════════════════════════════════════════════════
    # PENDING RE-ENTRIES
    # ═══════════════════════════════════════════════════════════════════

    def process_reentries(
        self,
        portfolio,
        current_date: pd.Timestamp,
        in_bullish_regime: bool,
        rebalance_freq: int,
    ) -> List[Dict[str, Any]]:
        """
        Re-enter positions that were closed yesterday due to corp actions.

        Returns a list of trade-log dicts.
        """
        if not portfolio.pending_reentry:
            return []

        logs: List[Dict[str, Any]] = []
        reentry_tickers = list(portfolio.pending_reentry.keys())

        reentry_contract = self.contract_mgr.resolve_entry_cycle(
            current_date, rebalance_freq
        )

        regime_str = "BULLISH" if in_bullish_regime else "BEARISH"

        # Fetch FnO data for tickers that need it
        fno_reentry: Dict = {}
        cash_reentry: Dict[str, float] = {}

        for ticker in reentry_tickers:
            info = portfolio.pending_reentry[ticker]
            strategy = (
                self.long_strategy if info["side"] == "long"
                else self.short_strategy
            )

            if strategy.needs_fno_data and ticker not in fno_reentry:
                fno_batch = self.fno.fetch(
                    [ticker], current_date, expiry=reentry_contract
                )
                fno_reentry.update(fno_batch)

            if strategy.needs_cash_data:
                cp = self._get_cash_price(ticker, current_date)
                if cp is not None:
                    cash_reentry[ticker] = cp

        for ticker in reentry_tickers:
            info = portfolio.pending_reentry[ticker]
            strategy = (
                self.long_strategy if info["side"] == "long"
                else self.short_strategy
            )
            trade_type = f"{info['side'].upper()}_REENTRY"

            # Determine contract label
            pos_label = (
                reentry_contract
                if strategy.has_expiry_legs
                else "none"
            )

            # Check we have the data we need
            has_fno = (
                not strategy.needs_fno_data
                or ticker in fno_reentry
            )
            has_cash = (
                not strategy.needs_cash_data
                or ticker in cash_reentry
            )

            if not (has_fno or has_cash):
                print(f"    WARN: Cannot re-enter {ticker}, no data")
                continue

            log = portfolio.build_and_enter(
                ticker=ticker,
                strategy=strategy,
                fno_data=fno_reentry.get(ticker),
                allocation=info["allocation"],
                current_date=current_date,
                regime=regime_str,
                contract_label=pos_label,
                cash_price=cash_reentry.get(ticker),
            )

            if log:
                log["trade_type"] = trade_type
                log["reason"] = f"REENTRY_AFTER_{info['reason']}"
                logs.append(log)
                anchor_price = log.get(
                    "futures_entry_price",
                    log.get("cash_entry_price", 0),
                )
                print(
                    f"    Re-entered {ticker} ({info['side']}) "
                    f"after {info['reason']} @ ₹{anchor_price:.2f}"
                )

        portfolio.pending_reentry = {}
        return logs

    # ═══════════════════════════════════════════════════════════════════
    # TODAY'S CORPORATE ACTIONS
    # ═══════════════════════════════════════════════════════════════════

    def check_and_handle(
        self,
        portfolio,
        current_date: pd.Timestamp,
        in_bullish_regime: bool,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Check held positions against today's corporate actions.

        Returns (trade_log_entries, daily_realized_pnl_from_corp_actions).
        """
        logs: List[Dict[str, Any]] = []
        daily_realized = 0.0

        all_held = portfolio.all_held_tickers
        if not all_held:
            return logs, daily_realized

        todays = self.corp_actions[
            self.corp_actions["Ex-Date"] == pd.Timestamp(current_date)
        ]
        if todays.empty:
            return logs, daily_realized

        div_actions = todays[todays["Type"] == "Dividend"]
        other_actions = todays[todays["Type"] != "Dividend"]

        held_div = [t for t in all_held if t in set(div_actions["Ticker"])]
        held_other = [t for t in all_held if t in set(other_actions["Ticker"])]

        affected = list(set(held_div + held_other))
        if not affected:
            return logs, daily_realized

        # Fetch FnO data grouped by contract label (only for positions with FnO legs)
        fno_tickers = [
            t for t in affected
            if portfolio.get_position(t) and portfolio.get_position(t).has_expiry_legs
        ]
        fno_corp: Dict = {}
        if fno_tickers:
            label_groups = portfolio.get_label_groups(fno_tickers)
            fno_corp = self.fno.fetch_by_label_groups(label_groups, current_date)

        # Fetch cash prices for positions with CASH legs
        cash_tickers = [
            t for t in affected
            if portfolio.get_position(t) and portfolio.get_position(t).has_cash_leg
        ]
        cash_prices: Dict[str, float] = {}
        if cash_tickers and self.cash_fetcher:
            cash_prices = self.cash_fetcher.fetch_prices(
                cash_tickers, current_date, self.cfg.trade_time_exit
            )

        # ── Dividends ───────────────────────────────────────────────────
        for ticker in held_div:
            log_entry, pnl = self._handle_dividend(
                portfolio, ticker, fno_corp, cash_prices,
                div_actions, current_date,
            )
            if log_entry:
                logs.append(log_entry)
                daily_realized += pnl

        # ── Bonus / Splits ──────────────────────────────────────────────
        for ticker in held_other:
            if ticker in portfolio.pending_reentry:
                continue  # already handled by large dividend above
            log_entry, pnl = self._handle_bonus_split(
                portfolio, ticker, fno_corp, cash_prices,
                other_actions, current_date,
            )
            if log_entry:
                logs.append(log_entry)
                daily_realized += pnl

        return logs, daily_realized

    # ── Dividend handling ───────────────────────────────────────────────
    def _handle_dividend(
        self,
        portfolio,
        ticker: str,
        fno_corp: Dict,
        cash_prices: Dict[str, float],
        div_actions: pd.DataFrame,
        current_date: pd.Timestamp,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """
        Handle a dividend event on *ticker*.

        Behaviour differs by instrument type:
        - **CASH legs**: always receive ``div_per_share × qty`` as income.
          Small dividends are credited without closing the position.
          Large dividends trigger close + re-entry (income still credited).
        - **FUT legs**: dividends adjust futures basis automatically.
          Small dividends are skipped entirely.
          Large dividends trigger close + re-entry (no cash income).
        """
        pos = portfolio.get_position(ticker)
        if pos is None:
            return None, 0.0

        div_row = div_actions[div_actions["Ticker"] == ticker]
        div_per_share = float(div_row.iloc[0]["Rs. per share"])

        # Determine current price from the anchor leg
        current_price = self._resolve_current_price(
            pos, ticker, fno_corp, cash_prices
        )
        if current_price is None:
            return None, 0.0

        qty = pos.quantity
        is_small_div = div_per_share / current_price < 0.02

        # ── CASH positions: small dividend → credit income, keep position ──
        if pos.has_cash_leg and is_small_div:
            div_income = div_per_share * qty
            portfolio.cash += div_income
            portfolio.cumulative_realized_pnl += div_income

            log = {
                "trade_type": "DIVIDEND_INCOME",
                "date": current_date,
                "ticker": ticker,
                "quantity": qty,
                "gross_pnl": div_income,
                "net_pnl": div_income,
                "txn_cost": 0,
                "reason": f"SMALL_DIV_{div_per_share:.2f}/sh",
                "regime": pos.regime,
            }
            print(
                f"    {ticker}: Small div (CASH) "
                f"₹{div_per_share:.2f} × {qty} = ₹{div_income:,.0f}"
            )
            return log, div_income

        # ── FUT-only positions: small dividend → skip entirely ──────────
        if not pos.has_cash_leg and is_small_div:
            return None, 0.0

        # ── Large dividend — close position + pending re-entry ──────────
        log, net_pnl = portfolio.exit_position(
            ticker,
            fno_corp.get(ticker),
            current_date,
            regime=pos.regime,
            reason=f"LARGE_DIV_{div_per_share:.2f}/sh",
            cash_price=cash_prices.get(ticker),
        )

        total_pnl = net_pnl

        if log:
            released = pos.entry_value + net_pnl

            # CASH positions receive dividend income on top of trade P&L
            div_income = 0.0
            if pos.has_cash_leg:
                div_income = div_per_share * qty
                portfolio.cash += div_income
                portfolio.cumulative_realized_pnl += div_income
                total_pnl += div_income
                log["dividend_income"] = div_income

            portfolio.pending_reentry[ticker] = {
                "side": pos.side,
                "allocation": released,
                "reason": "DIVIDEND",
            }

            log["dividend_per_share"] = div_per_share

            print(
                f"    {ticker}: Large div — closed {pos.side}, "
                f"div ₹{div_income:,.0f}, P&L ₹{net_pnl:,.0f}"
            )

        return log, total_pnl

    # ── Bonus / Split handling ──────────────────────────────────────────
    def _handle_bonus_split(
        self,
        portfolio,
        ticker: str,
        fno_corp: Dict,
        cash_prices: Dict[str, float],
        other_actions: pd.DataFrame,
        current_date: pd.Timestamp,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Handle a bonus or split event on *ticker*."""
        pos = portfolio.get_position(ticker)
        if pos is None:
            return None, 0.0

        # Check we have pricing data
        current_price = self._resolve_current_price(
            pos, ticker, fno_corp, cash_prices
        )
        if current_price is None:
            return None, 0.0

        action_type = other_actions[
            other_actions["Ticker"] == ticker
        ].iloc[0]["Type"]

        log, net_pnl = portfolio.exit_position(
            ticker,
            fno_corp.get(ticker),
            current_date,
            regime=pos.regime,
            reason=action_type.upper(),
            cash_price=cash_prices.get(ticker),
        )

        if log:
            released = pos.entry_value + net_pnl
            portfolio.pending_reentry[ticker] = {
                "side": pos.side,
                "allocation": released,
                "reason": action_type.upper(),
            }
            print(
                f"    {ticker}: {action_type} — closed {pos.side}, "
                f"P&L ₹{net_pnl:,.0f}, pending re-entry"
            )

        return log, net_pnl

    # ── Price resolution helper ─────────────────────────────────────────
    def _resolve_current_price(
        self,
        pos: Position,
        ticker: str,
        fno_corp: Dict,
        cash_prices: Dict[str, float],
    ) -> Optional[float]:
        """
        Get the current anchor price for a position.

        Tries FUT first (from fno_corp), then CASH (from cash_prices).
        Returns None if no price source is available.
        """
        # Try FUT
        if pos.has_futures_leg and ticker in fno_corp:
            fut_df = fno_corp[ticker].get("futures_data")
            if fut_df is not None and not fut_df.empty:
                fut_row = fut_df[
                    fut_df["timestamp"].dt.time == self.cfg.trade_time_exit
                ]
                if not fut_row.empty:
                    return float(fut_row.iloc[0]["close"])

        # Try CASH
        if pos.has_cash_leg and ticker in cash_prices:
            return cash_prices[ticker]

        return None