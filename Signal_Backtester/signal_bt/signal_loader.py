"""
Signal sheet loader and validator.

Accepts either a CSV path or in-memory DataFrame.  Validates the
schema, fills defaults, applies execution delay, and returns a clean
DataFrame ready for the engine loop.

Required columns:
    timestamp, ticker, entry_long, exit_long, entry_short, exit_short

Optional columns (filled with defaults if absent):
    instrument  → cfg.default_expiry's implied instrument (default "FUT")
    strike      → NaN (auto-select via OTM%)
    expiry      → cfg.default_expiry
    weight      → 1.0
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from backtest.signal_bt.config import SignalBacktestConfig


REQUIRED_COLS = [
    "timestamp", "ticker",
    "entry_long", "exit_long",
    "entry_short", "exit_short",
]

OPTIONAL_DEFAULTS = {
    "instrument": "FUT",
    "strike": float("nan"),
    "expiry": None,      # filled from config
    "weight": 1.0,
}


class SignalLoader:
    """Load, validate, and normalise signal sheets."""

    def __init__(self, cfg: SignalBacktestConfig):
        self.cfg = cfg

    # ── Public API ──────────────────────────────────────────────────────

    def load_csv(self, path: str) -> pd.DataFrame:
        """Read a CSV file and return a validated signal DataFrame."""
        df = pd.read_csv(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return self._validate(df)

    def from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate an in-memory DataFrame."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return self._validate(df)

    def apply_execution_delay(
        self, df: pd.DataFrame, delay_minutes: int
    ) -> pd.DataFrame:
        """
        Shift all signal timestamps forward by *delay_minutes*.

        The original signal time is preserved as ``signal_time``.
        The new ``execution_time`` is what the engine loop uses.
        """
        df = df.copy()
        df["signal_time"] = df["timestamp"]
        df["execution_time"] = (
            df["timestamp"] + pd.Timedelta(minutes=delay_minutes)
        )
        return df

    # ── Validation ──────────────────────────────────────────────────────

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        # Check required columns
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Signal sheet missing required columns: {missing}"
            )

        # Fill optional columns with defaults
        for col, default in OPTIONAL_DEFAULTS.items():
            if col not in df.columns:
                if col == "expiry":
                    df[col] = self.cfg.default_expiry
                else:
                    df[col] = default

        # Fill NaN expiry with config default
        df["expiry"] = df["expiry"].fillna(self.cfg.default_expiry)

        # Fill NaN weight with 1.0
        df["weight"] = df["weight"].fillna(1.0)

        # Ensure signal columns are int (0/1)
        for col in ["entry_long", "exit_long", "entry_short", "exit_short"]:
            df[col] = df[col].fillna(0).astype(int)

        # Sort by timestamp
        df = df.sort_values("timestamp").reset_index(drop=True)

        return df
