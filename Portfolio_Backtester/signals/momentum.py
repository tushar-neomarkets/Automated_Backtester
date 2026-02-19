"""
Vol-adjusted momentum signal.

Replicates the monolith's signal computation:
    momentum_raw   = 1 / (P_{t-1} / P_{t-LOOKBACK}) − 1
    vol            = rolling_std(shifted daily returns, LOOKBACK) × √LOOKBACK
    signal         = momentum_raw / vol

Universe is filtered to Nifty-50 constituents with positive weight.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from backtest.signals.base import BaseSignal


class MomentumSignal(BaseSignal):
    """
    Momentum signal generator.

    Parameters
    ----------
    df_cash            : long-form cash-close DataFrame
                         (columns: Date, Ticker, Close)
    nifty_constituents : constituent-weightage DataFrame
                         (index = NSE symbol, columns = month-end dates)
    lookback           : lookback window (trading days)
    """

    def __init__(
        self,
        df_cash: pd.DataFrame,
        nifty_constituents: pd.DataFrame,
        lookback: int,
    ):
        self.df_cash = df_cash.copy()
        self.nifty_constituents = nifty_constituents
        self.lookback = lookback

        # Pre-compute per-ticker signal columns
        self._df_with_signal = self._compute_signals()

    # ── Vectorised signal computation per ticker ────────────────────────
    def _compute_signals(self) -> pd.DataFrame:
        """Add momentum / vol / signal columns to the cash DataFrame."""

        def _per_ticker(group: pd.DataFrame) -> pd.DataFrame:
            g = group.copy()
            g["price_1m_ago"] = g["Close"].shift(1)
            g["price_12m_ago"] = g["Close"].shift(self.lookback)
            g["momentum_raw"] = 1.0 / (g["price_1m_ago"] / g["price_12m_ago"]) - 1.0
            g["daily_ret"] = g["Close"].pct_change()
            g["vol"] = (
                g["daily_ret"]
                .shift(1)
                .rolling(self.lookback, min_periods=self.lookback)
                .std()
                * np.sqrt(self.lookback)
            )
            g["signal_descriptor"] = g["momentum_raw"] / g["vol"]
            return g

        result = pd.concat(
            [_per_ticker(g) for _, g in self.df_cash.groupby("Ticker")]
        )
        return result.dropna(subset=["signal_descriptor"])

    # ── Generate signals for every rebalance date ───────────────────────
    def generate_all(
        self,
        rebalance_dates: List[pd.Timestamp],
    ) -> pd.DataFrame:
        """
        Return ``(rebalance_date, ticker, signal, price)`` rows for
        every rebalance date where valid constituent data exists.
        """
        rows: list = []

        for reb_date in rebalance_dates:
            # Determine the most recent weight-date ≤ rebalance date
            possible = [
                col
                for col in self.nifty_constituents.columns
                if col < reb_date
            ]
            if not possible:
                continue

            weight_date = max(possible)
            weights = self.nifty_constituents[weight_date]

            for ticker in self.nifty_constituents.index:
                ticker_data = self._df_with_signal[
                    self._df_with_signal["Ticker"] == ticker
                ]
                available = ticker_data[ticker_data["Date"] <= reb_date]
                if available.empty:
                    continue

                latest = available.iloc[-1]

                # Must be within 10 calendar days and have positive weight
                if (
                    (reb_date - latest["Date"]).days <= 10
                    and weights.get(ticker, 0) > 0
                ):
                    rows.append(
                        {
                            "rebalance_date": reb_date,
                            "ticker": ticker,
                            "signal": latest["signal_descriptor"],
                            "price": latest["Close"],
                        }
                    )

        df = pd.DataFrame(rows)
        if not df.empty:
            n_dates = df["rebalance_date"].nunique()
            print(
                f"  Generated {len(df)} signals across {n_dates} "
                f"rebalance dates "
                f"(avg {len(df) / n_dates:.1f} tickers/date)"
            )
        return df
