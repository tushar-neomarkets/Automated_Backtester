"""
Unified data-fetch layer for the signal-based backtester.

Wraps ``marketdata.fno_service.FnO`` with:
  • Per-(ticker, date, expiry, kind) caching — avoids redundant API calls
  • Exact-timestamp price lookup
  • Greek extraction (IV, delta, gamma, theta, vega, forward, TTM)
  • Contract-matching cascade (fm → nm → cm) for daily M2M repricing
  • ATM IV fetch via ``fno.get_atm_iv()``
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from backtest.signal_bt.config import SignalBacktestConfig


class SignalDataFetcher:
    """
    Stateful data layer with per-day caching.

    Usage::

        data = SignalDataFetcher(cfg)
        result = data.get_price_at("NIFTY", timestamp, kind="futures", expiry="cm")
        # result = {'close': 24150.0, 'expiry_date': date(2025,1,30), ...greeks}
    """

    def __init__(self, cfg: SignalBacktestConfig):
        from marketdata.fno_service import FnO as FnOService

        self.cfg = cfg
        self._svc = FnOService()
        self._cache: Dict[Tuple, pd.DataFrame] = {}
        # key = (ticker, date_str, expiry, kind)

    # ═══════════════════════════════════════════════════════════════════
    # PUBLIC: price at exact timestamp
    # ═══════════════════════════════════════════════════════════════════

    def get_price_at(
        self,
        ticker: str,
        timestamp: pd.Timestamp,
        kind: str = "futures",
        expiry: str = "cm",
    ) -> Optional[Dict]:
        """
        Get price + greeks at a timestamp.

        Matching order (mirrors overnight hedge's ``_filter_by_time``):
        1. Exact timestamp match
        2. Hour:minute match (handles :00 vs :59 across data sources)

        Returns None if no data for that day or no match found.
        """
        bars = self._fetch_day_bars(ticker, timestamp, kind, expiry)
        if bars is None or bars.empty:
            return None

        # 1. Exact match
        row = bars[bars["timestamp"] == timestamp]
        if not row.empty:
            return self._extract_row(row.iloc[0])

        # 2. Hour:minute match (FnO may use :00, signals use :59)
        hm_match = bars[
            (bars["timestamp"].dt.hour == timestamp.hour)
            & (bars["timestamp"].dt.minute == timestamp.minute)
        ]
        if not hm_match.empty:
            return self._extract_row(hm_match.iloc[0])

        return None

    def get_option_at(
        self,
        ticker: str,
        timestamp: pd.Timestamp,
        option_type: str,
        strike: float = None,
        otm_pct: float = None,
        ref_price: float = None,
        expiry: str = "cm",
    ) -> Optional[Dict]:
        """
        Get option price at timestamp.

        Strike resolution:
        1. If *strike* is provided → use exact strike
        2. If *otm_pct* + *ref_price* provided → compute target, find nearest
        3. Returns None if no chain available

        Returns dict with all standard fields + strike, option_type.
        """
        bars = self._fetch_day_bars(ticker, timestamp, "options", expiry)
        if bars is None or bars.empty:
            return None

        # Filter to option type
        typed = bars[bars["option_type"] == option_type]
        if typed.empty:
            return None

        # Resolve strike
        if strike is None:
            if otm_pct is not None and ref_price is not None:
                if option_type == "PE":
                    target = ref_price * (1 - otm_pct)
                else:
                    target = ref_price * (1 + otm_pct)
                strikes = typed["strike_price"].unique()
                strike = float(
                    strikes[
                        (pd.Series(strikes) - target).abs().argmin()
                    ]
                )
            else:
                return None

        # Filter to strike + timestamp (exact, then hour:minute)
        mask = (
            (typed["strike_price"] == strike)
            & (typed["timestamp"] == timestamp)
        )
        matched = typed[mask]
        if matched.empty:
            # Hour:minute fallback
            matched = typed[
                (typed["strike_price"] == strike)
                & (typed["timestamp"].dt.hour == timestamp.hour)
                & (typed["timestamp"].dt.minute == timestamp.minute)
            ]
        if matched.empty:
            # Intrinsic fallback
            if ref_price is not None:
                if option_type == "PE":
                    intrinsic = max(strike - ref_price, 0.05)
                else:
                    intrinsic = max(ref_price - strike, 0.05)
                return {
                    "close": intrinsic,
                    "strike": strike,
                    "option_type": option_type,
                    "expiry_date": None,
                    "ticker": f"{ticker} {int(strike)} {option_type} (intrinsic)",
                    "ttm": np.nan, "forward": np.nan,
                    "iv": np.nan, "delta": np.nan,
                    "gamma": np.nan, "theta": np.nan,
                    "vega": np.nan, "volume": 0, "oi": 0,
                }
            return None

        result = self._extract_row(matched.iloc[0])
        result["strike"] = strike
        result["option_type"] = option_type
        return result

    def get_atm_iv(
        self,
        ticker: str,
        timestamp: pd.Timestamp,
        expiry: str = "nm",
    ) -> Optional[float]:
        """Fetch ATM implied volatility via ``fno.get_atm_iv()``."""
        date_str = timestamp.strftime("%Y-%m-%d")
        try:
            vol_df = self._svc.get_atm_iv(
                ticker, date_str,
                interval=self.cfg.bar_interval,
                expiry=expiry,
            )
            if vol_df is None or vol_df.empty:
                return None
            vol_df["timestamp"] = pd.to_datetime(vol_df["timestamp"])

            # Exact match
            row = vol_df[vol_df["timestamp"] == timestamp]
            if not row.empty:
                return float(row.iloc[0]["atm_iv"])

            # Hour:minute fallback
            row = vol_df[
                (vol_df["timestamp"].dt.hour == timestamp.hour)
                & (vol_df["timestamp"].dt.minute == timestamp.minute)
            ]
            if not row.empty:
                return float(row.iloc[0]["atm_iv"])

            return None
        except Exception:
            return None

    # ═══════════════════════════════════════════════════════════════════
    # PUBLIC: contract matching (for M2M repricing)
    # ═══════════════════════════════════════════════════════════════════

    def find_contract_match(
        self,
        ticker: str,
        timestamp: pd.Timestamp,
        target_expiry_date: date_type,
        kind: str = "futures",
    ) -> Optional[Dict]:
        """
        Find the same contract across expiry labels.

        Cascades fm → nm → cm to find a bar whose ``expiry_date``
        matches *target_expiry_date*.
        """
        for label in ["fm", "nm", "cm"]:
            result = self.get_price_at(ticker, timestamp, kind, expiry=label)
            if result is None:
                continue
            if result.get("expiry_date") == target_expiry_date:
                return result
        return None

    # ═══════════════════════════════════════════════════════════════════
    # INTERNAL: caching + extraction
    # ═══════════════════════════════════════════════════════════════════

    def _fetch_day_bars(
        self,
        ticker: str,
        timestamp: pd.Timestamp,
        kind: str,
        expiry: str,
    ) -> Optional[pd.DataFrame]:
        """Fetch a full day of bars, caching the result."""
        date_str = timestamp.strftime("%Y-%m-%d")
        cache_key = (ticker, date_str, expiry, kind)

        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return cached if not cached.empty else None

        try:
            kwargs = {
                "start_date": date_str,
                "kind": kind,
                "interval": self.cfg.bar_interval,
                "expiry": expiry,
            }
            if self.cfg.include_greeks:
                kwargs["include_greeks"] = True

            df = self._svc.get_prices(ticker, **kwargs)

            # Fallback: retry without greeks if empty
            if (df is None or df.empty) and self.cfg.include_greeks:
                kwargs.pop("include_greeks", None)
                df = self._svc.get_prices(ticker, **kwargs)

            if df is not None and not df.empty:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                # Strip timezone — signals use naive timestamps
                if df["timestamp"].dt.tz is not None:
                    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
                if "expiry_date" in df.columns:
                    df["expiry_date"] = pd.to_datetime(
                        df["expiry_date"]
                    ).dt.date
                self._cache[cache_key] = df
                return df

        except Exception as exc:
            print(f"    Data fetch error {ticker} {kind} {expiry} {date_str}: {exc}")

        self._cache[cache_key] = pd.DataFrame()
        return None

    def _extract_row(self, row: pd.Series) -> Dict:
        """Extract a standard dict from a single data row."""
        result = {
            "close": float(row.get("close", np.nan)),
            "expiry_date": row.get("expiry_date"),
            "ticker": row.get("ticker", ""),
            "volume": int(row.get("volume", 0)),
            "oi": int(row.get("oi", 0)),
        }
        # Greeks (may or may not be present)
        for g in ["ttm", "forward", "iv", "delta", "gamma", "theta", "vega"]:
            val = row.get(g, np.nan)
            result[g] = float(val) if pd.notna(val) else np.nan

        return result

    def clear_cache(self) -> None:
        """Free all cached data (call between sweep runs if needed)."""
        self._cache.clear()