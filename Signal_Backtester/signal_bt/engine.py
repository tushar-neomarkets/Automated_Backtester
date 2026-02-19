"""
Signal-based backtest engine — signal-driven orchestrator with MBM output.

Loop structure (per trading day):
    1. Corp actions (equity only, once at open)
    2. FUT rolling check (once at open)
    3. Process all signals whose execution_time falls on this day
    4. MBM: mark-to-market at every minute bar (→ mbm_pnl.csv)
    5. Record daily summary row (→ daily_pnl.csv)
"""

from __future__ import annotations

from datetime import date as date_type, time as time_type, timedelta
from typing import Dict, List, Any, Optional

import pandas as pd
import numpy as np

from backtest.signal_bt.config import SignalBacktestConfig, SignalStrategyParams
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.trade import Trade
from backtest.signal_bt.trade_manager import TradeManager
from backtest.signal_bt.rolling import FuturesRoller
from backtest.signal_bt.corp_actions import SignalCorpActionHandler
from backtest.signal_bt.costs import BaseCostModel, FlatBPS, ZeroCost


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

        # Defaults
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

        # Output accumulators
        self.trade_log: List[Dict[str, Any]] = []
        self.daily_pnl_rows: List[Dict[str, Any]] = []
        self.mbm_pnl_rows: List[Dict[str, Any]] = []
        self.roll_log: List[Dict[str, Any]] = []
        self.corp_action_log: List[Dict[str, Any]] = []

        # Running P&L state (updated on every trade close)
        self._cumulative_realised: float = 0.0

    # ═══════════════════════════════════════════════════════════════════
    # MAIN LOOP
    # ═══════════════════════════════════════════════════════════════════

    def run(self) -> Dict[str, Any]:
        """
        Execute full backtest.

        Returns a results dict.
        """
        trading_dates = self._get_trading_dates()
        signals_by_date = self._build_signal_index_by_date()

        print(
            f"\n{'=' * 60}\n"
            f"Signal Backtest: {self.params.run_name}\n"
            f"  Dates: {self.cfg.start_date} → {self.cfg.end_date}\n"
            f"  Signals: {len(self.signals)} rows\n"
            f"  Trading days: {len(trading_dates)}\n"
            f"{'=' * 60}"
        )

        for day_idx, date in enumerate(trading_dates):
            close_time = pd.Timestamp.combine(date, self.cfg.market_close)

            # ── 1. Corp actions (once per day) ────────────────────────
            if self.corp_handler and self.trade_mgr.open_trades:
                corp_logs, to_reenter = self.corp_handler.check_and_handle(
                    self.trade_mgr.open_trades, date,
                )
                self.corp_action_log.extend(corp_logs)
                for trade in to_reenter:
                    self._close_and_log(trade, close_time, reason="CORP_ACTION")

            # ── 2. FUT rolling ────────────────────────────────────────
            if self.roller and self.trade_mgr.open_trades:
                open_time = pd.Timestamp.combine(date, self.cfg.market_open)
                roll_entries = self.roller.check_and_roll(
                    self.trade_mgr.open_trades, open_time,
                )
                self.roll_log.extend(roll_entries)

            # ── 3. Process signals for today ──────────────────────────
            day_signals = signals_by_date.get(date, [])
            day_signals.sort(key=lambda r: r["execution_time"])

            for sig_row in day_signals:
                exec_time = sig_row["execution_time"]
                self._process_signal(sig_row, exec_time)

            # ── 4. MBM: bar-by-bar MTM ───────────────────────────────
            if self.trade_mgr.open_trades:
                bars = self._generate_bar_times(date)
                for bar_time in bars:
                    self._record_mbm(bar_time)

            # ── 5. Daily summary at close ─────────────────────────────
            self._record_daily(date, close_time)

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
        instrument = sig_row.get("instrument", "FUT")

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
            else:
                print(f"    ⚠ ENTRY FAILED: {ticker} LONG {instrument} at {exec_time}")

        if sig_row.get("entry_short", 0) == 1:
            trade = self.trade_mgr.enter_trade(
                sig_row, exec_time, signal_time,
            )
            if trade:
                txn = self.cost_model.calculate(
                    trade.anchor_entry_price, trade.quantity,
                )
                self.trade_log.append(trade.to_entry_log(txn))
            else:
                print(f"    ⚠ ENTRY FAILED: {ticker} SHORT {instrument} at {exec_time}")

        # ── Exits ─────────────────────────────────────────────────────
        if sig_row.get("exit_long", 0) == 1:
            matches = self.trade_mgr.find_open_trades(ticker, direction=+1)
            if not matches:
                print(f"    ⚠ EXIT MISS: no open LONG trades for {ticker}")
            for trade in matches:
                self._close_and_log(trade, exec_time, signal_time, "SIGNAL_EXIT")

        if sig_row.get("exit_short", 0) == 1:
            matches = self.trade_mgr.find_open_trades(ticker, direction=-1)
            if not matches:
                print(f"    ⚠ EXIT MISS: no open SHORT trades for {ticker}")
            for trade in matches:
                self._close_and_log(trade, exec_time, signal_time, "SIGNAL_EXIT")

    def _close_and_log(
        self,
        trade: Trade,
        exec_time: pd.Timestamp,
        signal_time: pd.Timestamp = None,
        reason: str = "SIGNAL_EXIT",
    ) -> None:
        """Exit a trade, compute P&L, update cumulative, append to log."""
        closed = self.trade_mgr.exit_trade(
            trade, exec_time, signal_time, reason=reason,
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
        self._cumulative_realised += net
        self.trade_log.append(
            closed.to_exit_log(leg_pnls, gross, txn, net)
        )

    # ═══════════════════════════════════════════════════════════════════
    # MBM RECORDING (bar-by-bar)
    # ═══════════════════════════════════════════════════════════════════

    def _record_mbm(self, timestamp: pd.Timestamp) -> None:
        """Record one MBM row — MTM all open trades at this bar."""
        snapshots = self.trade_mgr.mark_to_market(timestamp)
        total_unrealised = sum(s["unrealised_pnl"] for s in snapshots)
        total_value = (
            self.cfg.initial_capital
            + self._cumulative_realised
            + total_unrealised
        )

        row = {
            "timestamp": timestamp,
            "total_value": total_value,
            "unrealised_pnl": total_unrealised,
            "cumulative_realised": self._cumulative_realised,
            "num_open_trades": len(self.trade_mgr.open_trades),
        }

        # Per-trade breakdown
        for snap in snapshots:
            tid = snap["trade_id"]
            row[f"trade_{tid}_ticker"] = snap["ticker"]
            row[f"trade_{tid}_dir"] = snap["direction"]
            row[f"trade_{tid}_unrealised"] = snap["unrealised_pnl"]

        self.mbm_pnl_rows.append(row)

    # ═══════════════════════════════════════════════════════════════════
    # DAILY RECORDING
    # ═══════════════════════════════════════════════════════════════════

    def _record_daily(self, date: date_type, last_bar: pd.Timestamp) -> None:
        """Record one daily-PnL row."""
        mtm_snapshots = self.trade_mgr.mark_to_market(last_bar)
        total_unrealised = sum(s["unrealised_pnl"] for s in mtm_snapshots)
        total_value = (
            self.cfg.initial_capital
            + self._cumulative_realised
            + total_unrealised
        )

        self.daily_pnl_rows.append({
            "date": date,
            "total_value": total_value,
            "unrealised_pnl": total_unrealised,
            "cumulative_realised": self._cumulative_realised,
            "num_open_trades": len(self.trade_mgr.open_trades),
            "num_closed_trades": len(self.trade_mgr.closed_trades),
        })

    # ═══════════════════════════════════════════════════════════════════
    # RESULTS
    # ═══════════════════════════════════════════════════════════════════

    def _build_results(self) -> Dict[str, Any]:
        """Package all outputs into the results dict."""
        df_daily = pd.DataFrame(self.daily_pnl_rows)
        df_mbm = pd.DataFrame(self.mbm_pnl_rows)
        df_trades = pd.DataFrame(self.trade_log)
        df_rolls = pd.DataFrame(self.roll_log) if self.roll_log else pd.DataFrame()
        df_corp = (
            pd.DataFrame(self.corp_action_log)
            if self.corp_action_log
            else pd.DataFrame()
        )

        from backtest.signal_bt.metrics import compute_signal_metrics

        metrics = compute_signal_metrics(
            df_daily, df_trades, self.cfg.initial_capital,
        )

        print(
            f"\n  Completed: {self.params.run_name}\n"
            f"  Total trades: {len(self.trade_mgr.closed_trades)}\n"
            f"  Rolls: {len(self.roll_log)}\n"
            f"  Txn costs: ₹{self.trade_mgr.total_transaction_costs:,.2f}\n"
            f"  MBM rows: {len(df_mbm)}\n"
        )

        return {
            "run_name": self.params.run_name,
            "params": self.params,
            "df_daily_pnl": df_daily,
            "df_mbm_pnl": df_mbm,
            "df_trades": df_trades,
            "df_rolls": df_rolls,
            "df_corp_actions": df_corp,
            "total_transaction_costs": self.trade_mgr.total_transaction_costs,
            **metrics,
        }

    # ═══════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════

    def _generate_bar_times(self, date: date_type) -> List[pd.Timestamp]:
        """Generate 1m bar timestamps for one trading day (HH:MM:59)."""
        start = pd.Timestamp.combine(date, self.cfg.market_open)
        end = pd.Timestamp.combine(date, self.cfg.market_close)
        bars = pd.date_range(start=start, end=end, freq="1min")
        # Snap to :59 to match API bar format
        return [b.replace(second=59) for b in bars]

    def _build_signal_index_by_date(
        self,
    ) -> Dict[date_type, List[pd.Series]]:
        """Group signals by execution_time date."""
        index: Dict[date_type, List[pd.Series]] = {}
        for _, row in self.signals.iterrows():
            d = row["execution_time"].date()
            index.setdefault(d, []).append(row)
        return index

    def _get_trading_dates(self) -> List[date_type]:
        """Trading calendar from cash close file, or weekday fallback."""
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