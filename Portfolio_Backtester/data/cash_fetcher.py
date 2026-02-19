"""
Cash (equity) price retrieval layer.

Provides intraday bar data via the API and falls
back to daily adjusted close from the pre-loaded price pivot table.

"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np

from backtest.config import BacktestConfig


class CashFetcher:
    """
    Stateful wrapper around the cash equity data service.

    Parameters
    ----------
    cfg         : global config (for interval, trade times)
    price_pivot : pre-loaded daily adjusted close pivot table
                  (index = Date, columns = Ticker, values = Close)
    """

    def __init__(
        self,
        cfg: BacktestConfig,
        price_pivot: pd.DataFrame,
    ):
        self.cfg = cfg
        self.price_pivot = price_pivot
        self._init_service()

        # In-memory cache: (ticker, date_str) → DataFrame of intraday bars
        self._cache: Dict[tuple, pd.DataFrame] = {}

    def _init_service(self) -> None:
        from marketdata import Cash
        self._svc = Cash()

    # ═══════════════════════════════════════════════════════════════════
    # SINGLE TICKER
    # ═══════════════════════════════════════════════════════════════════

    def get_price(
        self,
        ticker: str,
        date: pd.Timestamp,
        timestamp_filter=None,
    ) -> Optional[float]:
        """
        Get the cash equity price for *ticker* on *date*.

        If *timestamp_filter* is provided (a ``datetime.time``), fetches
        intraday bars at the configured interval and matches the
        specific bar.  Falls back to daily close from ``price_pivot``
        if the intraday bar is missing.

        Parameters
        ----------
        ticker           : NSE symbol
        date             : trading date
        timestamp_filter : ``datetime.time`` to match (e.g. 14:59:59)
                           Pass ``None`` for daily close only.

        Returns
        -------
        float or None if no price is available.
        """
        if timestamp_filter is not None:
            intraday_price = self._get_intraday_price(
                ticker, date, timestamp_filter
            )
            if intraday_price is not None:
                return intraday_price

        # Fallback: daily close from pivot table
        return self._get_daily_close(ticker, date)

    def _get_intraday_price(
        self,
        ticker: str,
        date: pd.Timestamp,
        timestamp_filter,
    ) -> Optional[float]:
        """Fetch intraday bars and extract the price at *timestamp_filter*."""
        bars = self._fetch_intraday(ticker, date)
        if bars is None or bars.empty:
            return None

        # Match the specific bar by time-of-day
        matched = bars[bars["timestamp"].dt.time == timestamp_filter]
        if matched.empty:
            return None

        price = matched.iloc[0]["close"]
        return float(price) if pd.notna(price) else None

    def _fetch_intraday(
        self,
        ticker: str,
        date: pd.Timestamp,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch intraday bars from the API with caching.

        Uses ``cash.get_prices(ticker, start_date, interval=...)``.
        Caches per (ticker, date) to avoid redundant API calls
        within the same trading day (entry, exit, MTM all need it).
        """
        date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
        cache_key = (ticker, date_str)

        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            df = self._svc.get_prices(
                ticker,
                start_date=date_str,
                interval=self.cfg.cash_interval,
            )
            if df is not None and len(df) > 0:
                # Normalise column name if needed
                if "timestamp" not in df.columns and "datetime" in df.columns:
                    df = df.rename(columns={"datetime": "timestamp"})
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                self._cache[cache_key] = df
                return df
        except Exception as exc:
            print(f"    Cash data missing for {ticker} on {date_str}: {exc}")

        self._cache[cache_key] = pd.DataFrame()  # cache the miss
        return None

    def _get_daily_close(
        self,
        ticker: str,
        date: pd.Timestamp,
    ) -> Optional[float]:
        """Look up daily adjusted close from the pre-loaded pivot table."""
        date_norm = pd.Timestamp(date).normalize()
        if (
            date_norm in self.price_pivot.index
            and ticker in self.price_pivot.columns
        ):
            val = self.price_pivot.loc[date_norm, ticker]
            if pd.notna(val):
                return float(val)
        return None

    # ═══════════════════════════════════════════════════════════════════
    # BATCH FETCH
    # ═══════════════════════════════════════════════════════════════════

    def fetch_prices(
        self,
        tickers: List[str],
        date: pd.Timestamp,
        timestamp_filter=None,
    ) -> Dict[str, float]:
        """
        Fetch cash prices for multiple tickers on a single date.

        Parameters
        ----------
        tickers          : list of NSE symbols
        date             : trading date
        timestamp_filter : ``datetime.time`` for intraday match (or None)

        Returns
        -------
        ``{ticker: price}`` — only tickers with valid prices are included.
        """
        result: Dict[str, float] = {}
        for t in tickers:
            p = self.get_price(t, date, timestamp_filter)
            if p is not None:
                result[t] = p
        return result

    # ═══════════════════════════════════════════════════════════════════
    # CACHE MANAGEMENT
    # ═══════════════════════════════════════════════════════════════════

    def clear_cache(self) -> None:
        """Clear the intraday bar cache (e.g. between sweep runs)."""
        self._cache.clear()