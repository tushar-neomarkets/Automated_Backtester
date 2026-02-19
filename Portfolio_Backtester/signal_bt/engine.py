"""
Signal-based backtest engine — minute-by-minute orchestrator.

Mirrors ``engine/backtest.py`` from the portfolio backtester but uses
a fundamentally different loop:

  Portfolio backtester:  daily loop → rebalance → exit all → enter new
  Signal backtester:     MBM loop  → check signals → enter/exit individual trades

Execution order per bar:
    1. FUT rolling (if TTM < threshold)
    2. Corp actions (equity only, once per day at open)
    3. Process signals at this bar's execution_time
    4. Mark-to-market all open trades
    5. Record daily row (at market-close bar only)
"""

from __future__ import annotations

from datetime import date as date_type, timedelta
from typing import Dict, List, Any, Optional

import pandas as pd
import numpy as np

from backtest.signal_bt.config import SignalBacktestConfig, SignalStrategyParams
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.trade import Trade
from backtest.signal_bt.trade_manager import TradeManager
from backtest.signal_bt.rolling import FuturesRoller
from backtest.signal_bt.corp_actions import SignalCorpActionHandler
from backtest.execution.costs import BaseCostModel, FlatBPS, ZeroCost


class SignalEngine:
    """
    Run a single signal-based backtest.

    Parameters
    ----------
    cfg             : fixed global config
    params          : per-run strategy parameters
    signals_df      : pre-loaded signal sheet (with ``execution_time`` column)
    data_fetcher    : unified data layer
    cost_model      : transaction-cost model (default: FlatBPS from params)
    corp_actions_df : equity corp actions (optional)
    """

    def __init__(
        self,
        cfg: SignalBacktestConfig,
        params: SignalStrategyParams,
        signals_df: pd.DataFrame,
        data_fetcher: SignalDataFetcher,
        cost_model: Optional[BaseCostModel] = None,
        corp_actions_df: Optional[pd.DataFrame] = None,
    ):
        self.cfg = cfg
        self.params = params
        self.signals = signals_df
        self.data = data_fetcher

        # Defaults (mirrors BacktestEngine pattern)
        if cost_model is None:
            cost_model = (
                FlatBPS(params.transaction_cost_bps)
                if params.transaction_cost_bps > 0
                else ZeroCost()
            )
        self.cost_model = cost_model

        # Sub-modules
        self.trade_mgr = TradeManager(cfg, data_fetcher, cost_model)
        self.roller = (
            FuturesRoller(cfg, data_fetcher)
            if cfg.fut_roll_enabled
            else None
        )
        self.corp_handler = (
            SignalCorpActionHandler(cfg, corp_actions_df, data_fetcher)
            if cfg.handle_corp_actions and corp_actions_df is not None
            else None
        )

        # Output accumulators (mirrors BacktestEngine)
        self.trade_log: List[Dict[str, Any]] = []
        self.daily_pnl_rows: List[Dict[str, Any]] = []
        self.roll_log: List[Dict[str, Any]] = []
        self.corp_action_log: List[Dict[str, Any]] = []

    # ═══════════════════════════════════════════════════════════════════
    # MAIN LOOP
    # ═══════════════════════════════════════════════════════════════════

    def run(self) -> Dict[str, Any]:
        """
        Execute full backtest — the MBM loop.

        Returns a results dict containing:
            run_name, params, df_daily_pnl, df_trades, df_rolls,
            metrics, total_transaction_costs
        """
        trading_dates = self._get_trading_dates()
        signal_index = self._build_signal_index()

        print(
            f"\n{'=' * 60}\n"
            f"Signal Backtest: {self.params.run_name}\n"
            f"  Dates: {self.cfg.start_date} → {self.cfg.end_date}\n"
            f"  Signals: {len(self.signals)} rows\n"
            f"  Trading days: {len(trading_dates)}\n"
            f"{'=' * 60}"
        )

        for day_idx, date in enumerate(trading_dates):
            bars = self._generate_bar_times(date)
            corp_checked = False

            for bar_time in bars:

                # ── 1. FUT rolling ────────────────────────────────────
                if self.roller and self.trade_mgr.open_trades:
                    roll_entries = self.roller.check_and_roll(
                        self.trade_mgr.open_trades, bar_time,
                    )
                    self.roll_log.extend(roll_entries)

                # ── 2. Corp actions (once per day, first bar) ─────────
                if not corp_checked and self.corp_handler:
                    corp_logs, to_reenter = self.corp_handler.check_and_handle(
                        self.trade_mgr.open_trades, date,
                    )
                    self.corp_action_log.extend(corp_logs)
                    # Force-exit trades affected by corp actions
                    for trade in to_reenter:
                        closed = self.trade_mgr.exit_trade(
                            trade, bar_time, reason="CORP_ACTION",
                        )
                        self.trade_log.append(closed.to_exit_log(
                            closed.calc_leg_pnls({
                                lg.leg.instrument: lg.exit_price
                                for lg in closed.legs
                            }),
                            closed.calc_total_pnl({
                                lg.leg.instrument: lg.exit_price
                                for lg in closed.legs
                            }),
                            0.0, 0.0,  # txn cost already counted in exit_trade
                        ))
                    corp_checked = True

                # ── 3. Process signals at this bar ────────────────────
                if bar_time in signal_index:
                    for sig_row in signal_index[bar_time]:
                        self._process_signal(sig_row, bar_time)

            # ── 4. Daily summary (end of day) ─────────────────────────
            if bars:
                last_bar = bars[-1]
                self._record_daily(date, last_bar)

            # Progress
            if (day_idx + 1) % 50 == 0:
                n_open = len(self.trade_mgr.open_trades)
                n_closed = len(self.trade_mgr.closed_trades)
                print(
                    f"  Day {day_idx + 1}/{len(trading_dates)} "
                    f"({date}) — open: {n_open}, closed: {n_closed}"
                )

        # ── Finalize ──────────────────────────────────────────────────
        return self._build_results()

    # ═══════════════════════════════════════════════════════════════════
    # SIGNAL PROCESSING
    # ═══════════════════════════════════════════════════════════════════

    def _process_signal(
        self, sig_row: pd.Series, exec_time: pd.Timestamp
    ) -> None:
        """Route a single signal row to enter or exit."""
        ticker = sig_row["ticker"]
        signal_time = sig_row.get("signal_time", exec_time)

        # ── Entries ───────────────────────────────────────────────────
        if sig_row.get("entry_long", 0) == 1:
            trade = self.trade_mgr.enter_trade(
                sig_row, exec_time, signal_time,
            )
            if trade:
                txn = self.cost_model.calculate(
                    trade.anchor_entry_price, trade.quantity,
                )
                self.trade_log.append(trade.to_entry_log(txn))

        if sig_row.get("entry_short", 0) == 1:
            trade = self.trade_mgr.enter_trade(
                sig_row, exec_time, signal_time,
            )
            if trade:
                txn = self.cost_model.calculate(
                    trade.anchor_entry_price, trade.quantity,
                )
                self.trade_log.append(trade.to_entry_log(txn))

        # ── Exits ─────────────────────────────────────────────────────
        if sig_row.get("exit_long", 0) == 1:
            instrument = sig_row.get("instrument")
            for trade in self.trade_mgr.find_open_trades(
                ticker, direction=+1, instrument=instrument,
            ):
                closed = self.trade_mgr.exit_trade(
                    trade, exec_time, signal_time, reason="SIGNAL_EXIT",
                )
                exit_prices = {
                    lg.leg.instrument: lg.exit_price for lg in closed.legs
                }
                leg_pnls = closed.calc_leg_pnls(exit_prices)
                gross = sum(leg_pnls.values())
                txn = self.cost_model.calculate(
                    closed.anchor_entry_price, closed.quantity,
                )
                net = gross - txn
                self.trade_log.append(
                    closed.to_exit_log(leg_pnls, gross, txn, net)
                )

        if sig_row.get("exit_short", 0) == 1:
            instrument = sig_row.get("instrument")
            for trade in self.trade_mgr.find_open_trades(
                ticker, direction=-1, instrument=instrument,
            ):
                closed = self.trade_mgr.exit_trade(
                    trade, exec_time, signal_time, reason="SIGNAL_EXIT",
                )
                exit_prices = {
                    lg.leg.instrument: lg.exit_price for lg in closed.legs
                }
                leg_pnls = closed.calc_leg_pnls(exit_prices)
                gross = sum(leg_pnls.values())
                txn = self.cost_model.calculate(
                    closed.anchor_entry_price, closed.quantity,
                )
                net = gross - txn
                self.trade_log.append(
                    closed.to_exit_log(leg_pnls, gross, txn, net)
                )

    # ═══════════════════════════════════════════════════════════════════
    # DAILY RECORDING
    # ═══════════════════════════════════════════════════════════════════

    def _record_daily(self, date: date_type, last_bar: pd.Timestamp) -> None:
        """
        Record one daily-PnL row (mirrors BacktestEngine's daily record).
        """
        mtm_snapshots = self.trade_mgr.mark_to_market(last_bar)

        total_unrealised = sum(s["unrealised_pnl"] for s in mtm_snapshots)
        n_open = len(self.trade_mgr.open_trades)

        # Realised P&L from trades closed today
        realised_today = 0.0
        for trade in self.trade_mgr.closed_trades:
            if (
                trade.exit_exec_time is not None
                and trade.exit_exec_time.date() == date
            ):
                exit_prices = {
                    lg.leg.instrument: lg.exit_price for lg in trade.legs
                }
                realised_today += trade.calc_total_pnl(exit_prices)

        # Running totals
        prev_cum_realised = (
            self.daily_pnl_rows[-1]["cumulative_realised"]
            if self.daily_pnl_rows
            else 0.0
        )
        cumulative_realised = prev_cum_realised + realised_today
        total_value = self.cfg.initial_capital + cumulative_realised + total_unrealised

        self.daily_pnl_rows.append({
            "date": date,
            "total_value": total_value,
            "unrealised_pnl": total_unrealised,
            "realised_pnl_today": realised_today,
            "cumulative_realised": cumulative_realised,
            "num_open_trades": n_open,
            "num_closed_trades": len(self.trade_mgr.closed_trades),
        })

    # ═══════════════════════════════════════════════════════════════════
    # RESULTS (mirrors BacktestEngine._build_results)
    # ═══════════════════════════════════════════════════════════════════

    def _build_results(self) -> Dict[str, Any]:
        """Package all outputs into the results dict."""
        df_daily = pd.DataFrame(self.daily_pnl_rows)
        df_trades = pd.DataFrame(self.trade_log)
        df_rolls = pd.DataFrame(self.roll_log) if self.roll_log else pd.DataFrame()
        df_corp = (
            pd.DataFrame(self.corp_action_log)
            if self.corp_action_log
            else pd.DataFrame()
        )

        # Compute metrics
        from backtest.signal_bt.metrics import compute_signal_metrics

        metrics = compute_signal_metrics(
            df_daily, df_trades, self.cfg.initial_capital,
        )

        print(
            f"\n  Completed: {self.params.run_name}\n"
            f"  Total trades: {len(self.trade_mgr.closed_trades)}\n"
            f"  Rolls: {len(self.roll_log)}\n"
            f"  Txn costs: ₹{self.trade_mgr.total_transaction_costs:,.2f}\n"
        )

        return {
            "run_name": self.params.run_name,
            "params": self.params,
            "df_daily_pnl": df_daily,
            "df_trades": df_trades,
            "df_rolls": df_rolls,
            "df_corp_actions": df_corp,
            "total_transaction_costs": self.trade_mgr.total_transaction_costs,
            **metrics,
        }

    # ═══════════════════════════════════════════════════════════════════
    # HELPERS (mirror BacktestEngine patterns)
    # ═══════════════════════════════════════════════════════════════════

    def _build_signal_index(
        self,
    ) -> Dict[pd.Timestamp, List[pd.Series]]:
        """
        Group signals by execution_time for O(1) lookup in the loop.

        Returns ``{execution_time: [signal_row, ...]}``
        """
        index: Dict[pd.Timestamp, List[pd.Series]] = {}
        for _, row in self.signals.iterrows():
            ts = row["execution_time"]
            index.setdefault(ts, []).append(row)
        return index

    def _generate_bar_times(
        self, date: date_type
    ) -> List[pd.Timestamp]:
        """
        Generate bar timestamps for one trading day at ``bar_interval``.

        E.g. for ``1m`` interval: 09:15:59, 09:16:59, ..., 15:29:59
        """
        freq_map = {
            "1m": "1min", "5m": "5min", "15m": "15min",
            "30m": "30min", "1h": "1h",
        }
        freq = freq_map.get(self.cfg.bar_interval, "1min")

        start = pd.Timestamp.combine(
            date, self.cfg.market_open
        )
        end = pd.Timestamp.combine(
            date, self.cfg.market_close
        )

        # Generate range at the given frequency
        bars = pd.date_range(start=start, end=end, freq=freq)
        return list(bars)

    def _get_trading_dates(self) -> List[date_type]:
        """
        Trading calendar between start and end date.

        Uses the cash close file (same as portfolio backtester).
        Falls back to weekday calendar if file unavailable.
        """
        start = pd.to_datetime(self.cfg.start_date).date()
        end = pd.to_datetime(self.cfg.end_date).date()

        try:
            cash_df = pd.read_csv(self.cfg.cash_close_path)
            cash_df["Date"] = pd.to_datetime(cash_df["Date"])
            all_dates = sorted(cash_df["Date"].dt.date.unique())
            return [d for d in all_dates if start <= d <= end]
        except Exception:
            print("    Warning: using weekday calendar (no cash_close file)")
            dates = []
            d = start
            while d <= end:
                if d.weekday() < 5:
                    dates.append(d)
                d += timedelta(days=1)
            return dates
