"""
Backtest engine — the main daily-loop orchestrator.

Execution order per trading day:
    1. Contract-label rollover (nm → cm if prev day was expiry)
    2. Regime detection
    3a. If rebalance day: exit all → generate signals → enter new
    3b. Else: process pending re-entries → handle corporate actions
    4. Mark-to-market → record daily PnL row

Supports mixed strategies: FnO-based, cash-based, or hybrid (cash + options).
Supports both frequency-based and custom-date rebalancing.
"""

from __future__ import annotations

from typing import Dict, List, Any, Optional, Tuple

import pandas as pd
import numpy as np

from backtest.config import BacktestConfig, StrategyParams
from backtest.data.data_loader import DataStore
from backtest.data.fno_fetcher import FnOFetcher
from backtest.data.cash_fetcher import CashFetcher
from backtest.instruments.strategy import Strategy, LONG_COLLAR, SHORT_COLLAR
from backtest.instruments.contract_manager import ContractManager
from backtest.signals.base import BaseSignal
from backtest.signals.weighting import get_weighting_fn
from backtest.execution.costs import BaseCostModel, FlatBPS, ZeroCost
from backtest.execution.slippage import BaseSlippage, ZeroSlippage
from backtest.portfolio.portfolio import Portfolio
from backtest.portfolio.corp_action_handler import CorpActionHandler
from backtest.engine.regime import EMARegime


class BacktestEngine:
    """
    Run a single backtest with given configuration and parameters.

    Parameters
    ----------
    cfg             : fixed global config
    params          : per-run strategy parameters
    data            : loaded data store
    signal_gen      : signal generator (must implement BaseSignal)
    fno_fetcher     : FnO data fetcher
    cash_fetcher    : Cash equity price fetcher
    corp_actions_df : loaded corporate-actions DataFrame
    long_strategy   : strategy template for the long side
    short_strategy  : strategy template for the short side
    cost_model      : transaction-cost model (default: FlatBPS from params)
    slippage_model  : slippage model (default: ZeroSlippage)
    """

    def __init__(
        self,
        cfg: BacktestConfig,
        params: StrategyParams,
        data: DataStore,
        signal_gen: BaseSignal,
        fno_fetcher: FnOFetcher,
        corp_actions_df: pd.DataFrame,
        cash_fetcher: Optional[CashFetcher] = None,
        long_strategy: Strategy = LONG_COLLAR,
        short_strategy: Strategy = SHORT_COLLAR,
        cost_model: Optional[BaseCostModel] = None,
        slippage_model: Optional[BaseSlippage] = None,
    ):
        self.cfg = cfg
        self.params = params
        self.data = data
        self.signal_gen = signal_gen
        self.fno = fno_fetcher
        self.cash_fetcher = cash_fetcher

        self.long_strategy = long_strategy
        self.short_strategy = short_strategy

        # Precompute data-requirement flags
        self._needs_fno = (
            long_strategy.needs_fno_data or short_strategy.needs_fno_data
        )
        self._needs_cash = (
            long_strategy.needs_cash_data or short_strategy.needs_cash_data
        )

        # Defaults
        if cost_model is None:
            cost_model = (
                FlatBPS(params.transaction_cost_bps)
                if params.transaction_cost_bps > 0
                else ZeroCost()
            )
        if slippage_model is None:
            slippage_model = ZeroSlippage()

        self.cost_model = cost_model
        self.slippage_model = slippage_model

        # Sub-components
        self.contract_mgr = ContractManager(
            data.raw_expiry_dates, data.all_dates
        )
        self.regime_detector = EMARegime(data.nifty_df, params.ema_col)

        self.portfolio = Portfolio(
            cfg.initial_capital, self.cost_model, self.slippage_model, cfg
        )

        self.corp_handler = CorpActionHandler(
            cfg,
            corp_actions_df,
            fno_fetcher,
            self.contract_mgr,
            long_strategy,
            short_strategy,
            cash_fetcher=cash_fetcher,
        )

        # Weighting function
        self.weighting_fn = get_weighting_fn(params.weight_scheme)

        # Output accumulators
        self.trade_log: List[Dict[str, Any]] = []
        self.daily_pnl_rows: List[Dict[str, Any]] = []
        self.mtm_rows: List[Dict[str, Any]] = []

    # ═══════════════════════════════════════════════════════════════════
    # REBALANCE DATE GENERATION
    # ═══════════════════════════════════════════════════════════════════

    def _build_rebalance_schedule(
        self, trading_dates: List[pd.Timestamp]
    ) -> List[pd.Timestamp]:
        """
        Generate the ordered list of rebalance dates.

        - ``"frequency"`` mode: every N-th trading day.
        - ``"custom"`` mode: only dates from ``custom_rebalance_dates``
          that fall on actual trading days.
        """
        if self.params.rebalance_mode == "custom":
            custom_set = set(
                pd.Timestamp(d)
                for d in self.params.custom_rebalance_dates
            )
            return [d for d in trading_dates if d in custom_set]
        else:
            return [
                trading_dates[i]
                for i in range(
                    0, len(trading_dates), self.params.rebalance_freq
                )
            ]

    # ═══════════════════════════════════════════════════════════════════
    # RUN
    # ═══════════════════════════════════════════════════════════════════

    def run(self) -> Dict[str, Any]:
        """
        Execute the full backtest and return a summary-metrics dict.
        """
        backtest_start = pd.Timestamp(self.cfg.start_date)
        backtest_end = pd.Timestamp(self.cfg.end_date)

        trading_dates = self.data.trading_dates_in_range(
            backtest_start, backtest_end
        )
        rebalance_dates = self._build_rebalance_schedule(trading_dates)
        rebalance_set = set(rebalance_dates)

        # Pre-compute all signals
        print("[3/10] Computing signals …")
        df_signals = self.signal_gen.generate_all(rebalance_dates)

        print("[4/10] Running backtest loop …")

        for i, current_date in enumerate(trading_dates):

            # ── 1. Contract rollover ────────────────────────────────────
            if i > 0 and self.contract_mgr.should_rollover(
                trading_dates[i - 1]
            ):
                self.portfolio.rollover_labels()

            if i % 250 == 0:
                print(
                    f"      Day {i + 1}/{len(trading_dates)}: "
                    f"{current_date.date()}"
                )

            daily_realized_pnl = 0.0

            # ── 2. Regime detection ─────────────────────────────────────
            is_bullish = self.regime_detector.detect(current_date)
            long_alloc, short_alloc = self.regime_detector.get_allocations(
                is_bullish,
                self.params.bullish_long_allocation,
                self.params.bullish_short_allocation,
                self.params.bearish_long_allocation,
                self.params.bearish_short_allocation,
            )
            regime_str = "BULLISH" if is_bullish else "BEARISH"

            # ── 3a. REBALANCE ───────────────────────────────────────────
            if current_date in rebalance_set:
                # Find next rebalance date (for contract cycle resolution)
                next_rebal = self._next_rebalance_date(
                    current_date, rebalance_dates
                )
                pnl = self._do_rebalance(
                    current_date,
                    df_signals,
                    regime_str,
                    long_alloc,
                    short_alloc,
                    next_rebal,
                )
                daily_realized_pnl += pnl
                self.portfolio.pending_reentry = {}

            # ── 3b. NON-REBALANCE ───────────────────────────────────────
            else:
                # Pending re-entries
                reentry_logs = self.corp_handler.process_reentries(
                    self.portfolio,
                    current_date,
                    is_bullish,
                    self.params.rebalance_freq,
                )
                self.trade_log.extend(reentry_logs)

                # Corporate actions
                corp_logs, corp_pnl = self.corp_handler.check_and_handle(
                    self.portfolio,
                    current_date,
                    is_bullish,
                )
                self.trade_log.extend(corp_logs)
                daily_realized_pnl += corp_pnl

            # ── 4. Mark-to-market ───────────────────────────────────────
            is_rebal = current_date in rebalance_set
            mtm = self._mark_to_market(current_date, is_rebal)

            # ── 5. Record output rows ───────────────────────────────────
            self.daily_pnl_rows.append(
                {
                    "date": current_date,
                    "cash": mtm["cash"],
                    "long_position_value": mtm["long_position_value"],
                    "long_put_value": mtm["long_put_value"],
                    "long_call_value": mtm["long_call_value"],
                    "short_position_value": mtm["short_position_value"],
                    "total_value": mtm["total_value"],
                    "num_long": len(self.portfolio.long_positions),
                    "num_short": len(self.portfolio.short_positions),
                    "regime": regime_str,
                    "long_allocation_pct": long_alloc * 100,
                    "short_allocation_pct": short_alloc * 100,
                }
            )

            self.mtm_rows.append(
                {
                    "date": current_date,
                    "total_nav": mtm["total_value"],
                    "long_unrealized_pnl": mtm["long_unrealized_pnl"],
                    "short_unrealized_pnl": mtm["short_unrealized_pnl"],
                    "total_unrealized_pnl": (
                        mtm["long_unrealized_pnl"]
                        + mtm["short_unrealized_pnl"]
                    ),
                    "daily_realized_pnl": daily_realized_pnl,
                    "cumulative_realized_pnl": self.portfolio.cumulative_realized_pnl,
                    "total_pnl": (
                        self.portfolio.cumulative_realized_pnl
                        + mtm["long_unrealized_pnl"]
                        + mtm["short_unrealized_pnl"]
                    ),
                    "regime": regime_str,
                }
            )

        return self._compute_results()

    # ═══════════════════════════════════════════════════════════════════
    # REBALANCE
    # ═══════════════════════════════════════════════════════════════════

    def _do_rebalance(
        self,
        current_date: pd.Timestamp,
        df_signals: pd.DataFrame,
        regime: str,
        long_alloc: float,
        short_alloc: float,
        next_rebalance_date: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Exit all positions then enter new ones.

        Returns the total daily realised P&L from exits.
        """
        print(
            f"      Rebalancing on {current_date.date()} — "
            f"Regime: {regime} "
            f"({long_alloc * 100:.0f}% L / {short_alloc * 100:.0f}% S)"
        )

        # ── Exit all existing positions ─────────────────────────────────
        fno_exit, cash_exit = self._fetch_exit_data(current_date)

        exit_logs, daily_pnl = self.portfolio.exit_all(
            fno_exit,
            current_date,
            regime,
            reason="EXPIRY_SETTLEMENT",
            is_actual_expiry=(
                current_date in self.data.monthly_expiry_set
            ),
            cash_prices=cash_exit,
        )
        self.trade_log.extend(exit_logs)

        # ── Signal selection ────────────────────────────────────────────
        signals_today = df_signals[
            df_signals["rebalance_date"] == current_date
        ].copy()
        if signals_today.empty:
            return daily_pnl

        long_cands, short_cands = self.weighting_fn(
            signals_today,
            self.params.top_long_stocks,
            self.params.top_short_stocks,
        )

        # ── Resolve entry contract cycle ────────────────────────────────
        if self.params.rebalance_mode == "custom":
            entry_contract = self.contract_mgr.resolve_entry_cycle(
                current_date, next_rebalance_date=next_rebalance_date
            )
        else:
            entry_contract = self.contract_mgr.resolve_entry_cycle(
                current_date,
                rebalance_freq=self.params.rebalance_freq,
            )

        # ── Enter long positions ────────────────────────────────────────
        cash_for_allocation = self.portfolio.cash
        long_capital = cash_for_allocation * long_alloc

        if len(long_cands) > 0 and long_alloc > 0:
            long_tickers = long_cands["ticker"].tolist()
            fno_long, cash_long = self._fetch_entry_data(
                long_tickers, current_date, entry_contract,
                self.long_strategy,
            )

            for _, row in long_cands.iterrows():
                ticker = row["ticker"]
                alloc = long_capital * row["weight"]

                # Determine contract label for this position
                pos_label = (
                    entry_contract
                    if self.long_strategy.has_expiry_legs
                    else "none"
                )

                log = self.portfolio.build_and_enter(
                    ticker,
                    self.long_strategy,
                    fno_long.get(ticker),
                    alloc,
                    current_date,
                    regime,
                    pos_label,
                    cash_price=cash_long.get(ticker),
                )
                if log:
                    self.trade_log.append(log)

        # ── Enter short positions ───────────────────────────────────────
        short_capital = cash_for_allocation * short_alloc

        if len(short_cands) > 0 and short_alloc > 0:
            short_tickers = short_cands["ticker"].tolist()
            fno_short, cash_short = self._fetch_entry_data(
                short_tickers, current_date, entry_contract,
                self.short_strategy,
            )

            for _, row in short_cands.iterrows():
                ticker = row["ticker"]
                alloc = short_capital * row["weight"]

                pos_label = (
                    entry_contract
                    if self.short_strategy.has_expiry_legs
                    else "none"
                )

                log = self.portfolio.build_and_enter(
                    ticker,
                    self.short_strategy,
                    fno_short.get(ticker),
                    alloc,
                    current_date,
                    regime,
                    pos_label,
                    cash_price=cash_short.get(ticker),
                )
                if log:
                    self.trade_log.append(log)

        return daily_pnl

    # ═══════════════════════════════════════════════════════════════════
    # DATA FETCH HELPERS
    # ═══════════════════════════════════════════════════════════════════

    def _fetch_exit_data(
        self, current_date: pd.Timestamp
    ) -> Tuple[Dict, Dict[str, float]]:
        """Fetch FnO + cash data needed to exit all held positions."""
        fno_exit: Dict = {}
        cash_exit: Dict[str, float] = {}

        exit_tickers = self.portfolio.all_held_tickers
        if not exit_tickers:
            return fno_exit, cash_exit

        # FnO data for positions with expiry legs
        fno_tickers = self.portfolio.get_tickers_needing_fno()
        if fno_tickers:
            label_groups = self.portfolio.get_label_groups(fno_tickers)
            fno_exit = self.fno.fetch_by_label_groups(
                label_groups, current_date
            )

        # Cash data for positions with CASH legs
        cash_tickers = self.portfolio.get_tickers_needing_cash()
        if cash_tickers:
            cash_exit = self.cash_fetcher.fetch_prices(
                cash_tickers, current_date, self.cfg.trade_time_exit
            )

        return fno_exit, cash_exit

    def _fetch_entry_data(
        self,
        tickers: List[str],
        current_date: pd.Timestamp,
        entry_contract: str,
        strategy: Strategy,
    ) -> Tuple[Dict, Dict[str, float]]:
        """Fetch FnO + cash data needed to enter new positions."""
        fno_data: Dict = {}
        cash_data: Dict[str, float] = {}

        if strategy.needs_fno_data:
            fno_data = self.fno.fetch(
                tickers, current_date, expiry=entry_contract
            )

        if strategy.needs_cash_data:
            cash_data = self.cash_fetcher.fetch_prices(
                tickers, current_date, self.cfg.trade_time_entry
            )

        return fno_data, cash_data

    def _fetch_mtm_data(
        self, current_date: pd.Timestamp
    ) -> Tuple[Dict, Dict[str, float]]:
        """Fetch FnO + cash data for daily mark-to-market."""
        fno_mtm: Dict = {}
        cash_mtm: Dict[str, float] = {}

        tickers = self.portfolio.all_held_tickers
        if not tickers:
            return fno_mtm, cash_mtm

        fno_tickers = self.portfolio.get_tickers_needing_fno()
        if fno_tickers:
            label_groups = self.portfolio.get_label_groups(fno_tickers)
            fno_mtm = self.fno.fetch_by_label_groups(
                label_groups, current_date
            )

        cash_tickers = self.portfolio.get_tickers_needing_cash()
        if cash_tickers:
            cash_mtm = self.cash_fetcher.fetch_prices(
                cash_tickers, current_date, self.cfg.trade_time_mtm
            )

        return fno_mtm, cash_mtm

    # ═══════════════════════════════════════════════════════════════════
    # MARK-TO-MARKET
    # ═══════════════════════════════════════════════════════════════════

    def _mark_to_market(
        self,
        current_date: pd.Timestamp,
        is_rebalance_day: bool,
    ) -> Dict[str, Any]:
        """Fetch market data for MTM and delegate to portfolio."""
        if is_rebalance_day:
            return self.portfolio.mark_to_market({}, True)

        fno_mtm, cash_mtm = self._fetch_mtm_data(current_date)
        return self.portfolio.mark_to_market(
            fno_mtm, False, cash_prices=cash_mtm
        )

    # ═══════════════════════════════════════════════════════════════════
    # UTILITIES
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _next_rebalance_date(
        current_date: pd.Timestamp,
        rebalance_dates: List[pd.Timestamp],
    ) -> Optional[pd.Timestamp]:
        """Return the rebalance date immediately after *current_date*."""
        for d in rebalance_dates:
            if d > current_date:
                return d
        return None

    # ═══════════════════════════════════════════════════════════════════
    # RESULTS
    # ═══════════════════════════════════════════════════════════════════

    def _compute_results(self) -> Dict[str, Any]:
        """Compute summary metrics from the accumulated daily data."""
        from backtest.metrics.performance import compute_metrics

        df_daily = pd.DataFrame(self.daily_pnl_rows)
        df_trades = pd.DataFrame(self.trade_log)

        metrics = compute_metrics(
            df_daily, df_trades, self.cfg.initial_capital
        )

        return {
            "run_name": self.params.run_name,
            "params": self.params,
            "df_daily_pnl": df_daily,
            "df_trades": df_trades,
            "df_mtm": pd.DataFrame(self.mtm_rows),
            **metrics,
        }