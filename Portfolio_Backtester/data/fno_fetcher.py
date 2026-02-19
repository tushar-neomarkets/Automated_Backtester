"""
FnO data retrieval layer.

Wraps the internal ``marketdata.fno_service.FnO`` API and adds:
  • Ticker name-change resolution (``get_old_name``)
  • Batch fetch with per-ticker error handling
  • Option exit-price lookup with intrinsic-value fallback
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any

from backtest.config import BacktestConfig


class FnOFetcher:
    """Stateful wrapper around the FnO data service."""

    def __init__(self, cfg: BacktestConfig):
        self.cfg = cfg
        self._init_service()
        self._load_name_changes()

    # ── Internal init ───────────────────────────────────────────────────
    def _init_service(self) -> None:
        print("Initialising FnO services …")
        from marketdata.fno_service import FnO as FnOService

        self._svc = FnOService()

    def _load_name_changes(self) -> None:
        self._name_changes = pd.read_csv(
            self.cfg.name_change_path,
            names=["Full Name", "Old Ticker", "New Ticker", "Date"],
            index_col=False,
        )
        self._name_changes["Date"] = pd.to_datetime(
            self._name_changes["Date"], format="%d-%b-%Y"
        )

    # ── Name resolution ─────────────────────────────────────────────────
    def get_old_name(self, ticker: str, date) -> str:
        """Return the ticker symbol that was valid on *date*."""
        matches = self._name_changes[self._name_changes["New Ticker"] == ticker]
        if matches.empty:
            return ticker
        applicable = matches[matches["Date"] > pd.to_datetime(date)]
        return applicable.iloc[0]["Old Ticker"] if not applicable.empty else ticker

    # ── Batch data fetch ────────────────────────────────────────────────
    def fetch(
        self,
        tickers: List[str],
        date,
        expiry: str = "cm",
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Fetch futures + options data for *tickers* on *date*.

        Parameters
        ----------
        tickers : list of NSE symbols
        date    : trade date
        expiry  : contract cycle label — ``'cm'``, ``'nm'``, ``'fm'``

        Returns
        -------
        dict  ``{ticker: {'futures_data': df, 'options_data': df}}``
        """
        result: Dict[str, Dict[str, pd.DataFrame]] = {}
        date_str = pd.Timestamp(date).strftime("%Y-%m-%d")

        for ticker in tickers:
            old_name = self.get_old_name(ticker, date)
            try:
                fut = self._svc.get_prices(
                    old_name,
                    start_date=date_str,
                    kind="futures",
                    expiry=expiry,
                    include_greeks=True,
                )
                opt = self._svc.get_prices(
                    old_name,
                    start_date=date_str,
                    kind="options",
                    expiry=expiry,
                    include_greeks=True,
                )
                result[ticker] = {"futures_data": fut, "options_data": opt}
            except Exception as exc:
                print(f"    FnO data missing for {ticker} ({old_name}): {exc}")

        return result

    def fetch_by_label_groups(
        self,
        label_groups: Dict[str, List[str]],
        date,
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Fetch FnO data for tickers grouped by their contract-expiry label.

        Parameters
        ----------
        label_groups : ``{'cm': ['INFY','TCS'], 'nm': ['SBIN']}``
        date         : trade date

        Returns
        -------
        Merged dict of per-ticker data (same format as ``fetch``).
        """
        merged: Dict[str, Dict[str, pd.DataFrame]] = {}
        for label, tickers in label_groups.items():
            merged.update(self.fetch(tickers, date, expiry=label))
        return merged


# ═══════════════════════════════════════════════════════════════════════════
# Option pricing helpers
# ═══════════════════════════════════════════════════════════════════════════

def get_option_price(
    opt_data: pd.DataFrame,
    strike: float,
    option_type: str,
    futures_price: float,
    timestamp_filter,
) -> float:
    """
    Look up the market price of an option from the chain.

    Falls back to **intrinsic value** if the chain row is missing or NaN.

    Parameters
    ----------
    opt_data         : options DataFrame (must have ``timestamp``,
                       ``option_type``, ``strike_price``, ``close``)
    strike           : strike price to look up
    option_type      : ``'PE'`` or ``'CE'``
    futures_price    : underlying futures price (for intrinsic fallback)
    timestamp_filter : ``datetime.time`` to match on ``timestamp``

    Returns
    -------
    float – option close price or intrinsic value
    """
    rows = opt_data[
        (opt_data["timestamp"].dt.time == timestamp_filter)
        & (opt_data["option_type"] == option_type)
        & (opt_data["strike_price"] == strike)
    ]
    if not rows.empty:
        price = rows.iloc[0]["close"]
        if pd.notna(price):
            return float(price)

    # Intrinsic-value fallback
    if option_type == "PE":
        return max(strike - futures_price, 0.0)
    return max(futures_price - strike, 0.0)


def select_strike(
    opt_data: pd.DataFrame,
    futures_price: float,
    option_type: str,
    otm_offset: float,
    timestamp_filter,
) -> tuple[float, float]:
    """
    Select the nearest strike to a target and return ``(strike, premium)``.

    Target is computed as:
      • PE → ``futures_price * (1 - otm_offset)``
      • CE → ``futures_price * (1 + otm_offset)``

    Returns ``(np.nan, 0.0)`` if the option chain is empty.
    """
    if option_type == "PE":
        target = futures_price * (1 - otm_offset)
    else:
        target = futures_price * (1 + otm_offset)

    chain = opt_data[
        (opt_data["timestamp"].dt.time == timestamp_filter)
        & (opt_data["option_type"] == option_type)
    ].copy()

    if chain.empty:
        return np.nan, 0.0

    chain["strike_diff"] = (chain["strike_price"] - target).abs()
    nearest = chain.loc[chain["strike_diff"].idxmin()]
    return float(nearest["strike_price"]), float(nearest["close"])
