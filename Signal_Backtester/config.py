"""
Centralised configuration for the long-short backtesting engine.

Split into two layers:
  • BacktestConfig  – fixed per run (paths, dates, capital, trade times)
  • StrategyParams  – varies per parameter-sweep iteration
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import datetime as dt_module
import os


# ═══════════════════════════════════════════════════════════════════════════
# FIXED CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class BacktestConfig:
    """Immutable settings shared across every sweep run."""

    # ── Date range ──────────────────────────────────────────────────────
    start_date: str = "2025-01-01"
    end_date: str   = "2025-03-28"

    # ── Capital ─────────────────────────────────────────────────────────
    initial_capital: float = 10_000_000

    # ── Execution timestamps (15-min bar endings) ───────────────────────
    trade_time_entry: dt_module.time = dt_module.time(14, 59, 59)  # entry execution
    trade_time_exit:  dt_module.time = dt_module.time(14, 59, 59)  # exit execution
    trade_time_mtm:   dt_module.time = dt_module.time(15, 14, 59)  # daily MTM

    # ── OTM offsets (fraction of futures price) ─────────────────────────
    put_otm_offset:  float = 0.05
    call_otm_offset: float = 0.05

    # ── Cash (equity) data ──────────────────────────────────────────────
    cash_interval: str = "1m"    # interval for intraday cash price bars (MBM)

    # ── File paths ──────────────────────────────────────────────────────
    expiry_file_path: str = (
        r"\\10.211.8.76\GFD MBM Data\Auxiliary Data\Expiry File_2025.xlsx"
    )
    nifty_constituents_path: str = (
        r"misc-data\Nifty_Weightage_Oct_2025 1.csv"
    )
    cash_close_path: str = (
        r"misc-data\all_fno_adj_cash_close 2.csv"
    )
    name_mapping_path: str = (
        r"misc-data\osc_sheet_51 4.csv"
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
    name_change_path: str = (
        r"\\10.211.8.76\GFD MBM Data\PG_staging_files"
        r"\Securities\symbolchange_NSE.csv"
    )

    # ── Output ──────────────────────────────────────────────────────────
    results_dir: str = r"mom-collar-results-rebal-parameter-sweep"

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
class StrategyParams:
    """Parameters that change between parameter-sweep iterations."""

    # ── Allocation fractions ────────────────────────────────────────────
    bullish_long_allocation:  float = 0.0
    bullish_short_allocation: float = 1.0
    bearish_long_allocation:  float = 0.0
    bearish_short_allocation: float = 1.0

    # ── Portfolio construction ──────────────────────────────────────────
    top_long_stocks:  int = 0
    top_short_stocks: int = 5

    # ── Signal parameters ───────────────────────────────────────────────
    lookback: int = 21

    # ── Regime detection ────────────────────────────────────────────────
    ema_span: int = 21

    # ── Rebalancing ─────────────────────────────────────────────────────
    rebalance_freq: int = 5                              # trading days between rebalances
    rebalance_mode: str = "frequency"                    # "frequency" | "custom"
    custom_rebalance_dates: List[str] = field(           # used only when mode == "custom"
        default_factory=list                             # e.g. ["2025-01-15", "2025-02-28"]
    )

    # ── Execution costs ─────────────────────────────────────────────────
    transaction_cost_bps: float = 0.0
    slippage_bps: float = 0.0

    # ── Weighting scheme ────────────────────────────────────────────────
    weight_scheme: str = "equal"   # "equal" | "signal"

    @property
    def ema_col(self) -> str:
        return f"EMA_{self.ema_span}"

    @property
    def run_name(self) -> str:
        rebal_tag = (
            f"_RF{self.rebalance_freq}"
            if self.rebalance_mode == "frequency"
            else f"_RCUSTOM{len(self.custom_rebalance_dates)}"
        )
        return (
            f"BL{int(self.bullish_long_allocation * 100)}"
            f"_BS{int(self.bullish_short_allocation * 100)}"
            f"_BeL{int(self.bearish_long_allocation * 100)}"
            f"_BeS{int(self.bearish_short_allocation * 100)}"
            f"_TL{self.top_long_stocks}_TS{self.top_short_stocks}"
            f"_LB{self.lookback}_EMA{self.ema_span}"
            f"{rebal_tag}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT PARAMETER GRID
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_PARAMETER_GRID: Dict[str, List[Any]] = {
    "bullish_long_allocation":  [0.0],
    "bullish_short_allocation": [1.0],
    "bearish_long_allocation":  [0.0],
    "bearish_short_allocation": [1.0],
    "top_long_stocks":  [0],
    "top_short_stocks": [5],
    "lookback":         [21],
    "ema_span":         [21],
    "rebalance_freq":   [3, 5, 7, 10],
}