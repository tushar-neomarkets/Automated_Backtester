"""
Centralised configuration for the signal-based backtesting engine.

Split into two layers (mirroring the portfolio backtester):
  • SignalBacktestConfig  – fixed per run (paths, dates, capital, intervals)
  • SignalStrategyParams  – varies per parameter-sweep iteration
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import datetime as dt_module
import os


# ═══════════════════════════════════════════════════════════════════════════
# FIXED CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SignalBacktestConfig:
    """Immutable settings shared across every sweep run."""

    # ── Date range ──────────────────────────────────────────────────────
    start_date: str = "2025-01-01"
    end_date: str   = "2025-03-28"

    # ── Capital ─────────────────────────────────────────────────────────
    initial_capital: float = 10_000_000

    # ── Data interval ───────────────────────────────────────────────────
    bar_interval: str = "1m"             # MBM loop resolution

    # ── Execution delay ─────────────────────────────────────────────────
    execution_delay_minutes: int = 0     # shift signal → actual execution

    # ── Default contract / strike settings ──────────────────────────────
    default_expiry: str = "cm"           # when signal sheet doesn't specify
    default_otm_pct: float = 0.05        # 5 % OTM when strike not explicit

    # ── FUT rolling ─────────────────────────────────────────────────────
    fut_roll_enabled: bool = True
    fut_roll_ttm_days: int = 3           # roll when TTM < N calendar days

    # ── Greeks ──────────────────────────────────────────────────────────
    include_greeks: bool = True

    # ── Asset type ──────────────────────────────────────────────────────
    asset_type: str = "index"            # "index" | "equity"

    # ── Corp actions (equity only) ──────────────────────────────────────
    handle_corp_actions: bool = False

    # ── Market hours ────────────────────────────────────────────────────
    market_open:  dt_module.time = dt_module.time(9, 15, 0)
    market_close: dt_module.time = dt_module.time(15, 29, 59)

    # ── File paths (shared with portfolio backtester where applicable) ──
    cash_close_path: str = (
        r"misc-data\all_fno_adj_cash_close 2.csv"
    )
    name_change_path: str = (
        r"\\10.211.8.76\GFD MBM Data\PG_staging_files"
        r"\Securities\symbolchange_NSE.csv"
    )
    dividends_file: str = (
        r"\\10.211.8.76\GFD MBM Data\PG_staging_files"
        r"\Fundamental\Corporate_Actions\dividends.csv"
    )
    bonus_file: str = (
        r"\\10.211.8.76\GFD MBM Data\PG_staging_files"
        r"\Fundamental\Corporate_Actions\bonus.csv"
    )
    splits_file: str = (
        r"\\10.211.8.76\GFD MBM Data\PG_staging_files"
        r"\Fundamental\Corporate_Actions\splits.csv"
    )

    # ── Output ──────────────────────────────────────────────────────────
    results_dir: str = r"signal-bt-results"

    @property
    def plots_dir(self) -> str:
        return os.path.join(self.results_dir, "plots")

    def ensure_dirs(self) -> None:
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# PER-RUN STRATEGY PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SignalStrategyParams:
    """Parameters that change between parameter-sweep iterations."""

    # ── Execution costs ─────────────────────────────────────────────────
    transaction_cost_bps: float = 7.0
    slippage_bps: float = 0.0

    # ── Signal source ───────────────────────────────────────────────────
    signal_source: str = "csv"           # "csv" | "internal"
    signal_csv_path: str = ""

    # ── Internal signal gen params (when signal_source == "internal") ──
    ema_span: int = 50
    signal_timeframe: str = "1h"         # bar interval for signal generation

    # ── Hedge / overlay (optional) ──────────────────────────────────────
    hedge_enabled: bool = False
    hedge_otm_pct: float = 0.03
    hedge_expiry: str = "cm"
    hedge_entry_time: dt_module.time = dt_module.time(15, 14, 59)
    hedge_exit_time:  dt_module.time = dt_module.time(9, 30, 59)

    @property
    def run_name(self) -> str:
        src = self.signal_source[:3].upper()
        return (
            f"SIG_{src}"
            f"_EMA{self.ema_span}"
            f"_TF{self.signal_timeframe}"
            f"_TC{int(self.transaction_cost_bps)}"
            f"{'_HEDGE' if self.hedge_enabled else ''}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT PARAMETER GRID
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_SIGNAL_GRID: Dict[str, List[Any]] = {
    "ema_span":             [50],
    "signal_timeframe":     ["1h"],
    "transaction_cost_bps": [7.0],
    "hedge_enabled":        [False],
    "hedge_otm_pct":        [0.03],
    "hedge_expiry":         ["cm"],
}
