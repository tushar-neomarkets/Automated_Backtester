"""
Corporate-action handler for signal-based equity trades.

Mirrors ``portfolio/corp_action_handler.py`` from the portfolio backtester
but adapted for per-trade handling (not portfolio-wide):
  • Small dividends (< 2% of price) → skip (no futures adjustment needed)
  • Large dividends (≥ 2%) → force exit trade, mark for re-entry
  • Bonus / splits → force exit trade, mark for re-entry

Only activated when ``cfg.asset_type == "equity"`` and
``cfg.handle_corp_actions is True``.
"""

from __future__ import annotations

from typing import Dict, List, Any, Tuple, Optional

import pandas as pd
import numpy as np

from backtest.signal_bt.config import SignalBacktestConfig
from backtest.signal_bt.data_fetcher import SignalDataFetcher
from backtest.signal_bt.trade import Trade


# ═══════════════════════════════════════════════════════════════════════════
# LOAD CORPORATE ACTIONS (reuses file format from portfolio backtester)
# ═══════════════════════════════════════════════════════════════════════════

def load_corporate_actions(cfg: SignalBacktestConfig) -> pd.DataFrame:
    """
    Load and merge dividends, bonus, and splits into a single DataFrame.

    Columns: ``ticker, ex_date, action_type, value``
      • dividend  → value = dividend per share
      • bonus     → value = bonus ratio (e.g. 1.0 for 1:1)
      • split     → value = split ratio (e.g. 2.0 for 2:1)
    """
    records = []

    # Dividends
    try:
        div = pd.read_csv(cfg.dividends_file)
        div["Ex-Date"] = pd.to_datetime(div["Ex-Date"])
        for _, row in div.iterrows():
            records.append({
                "ticker": row.get("Symbol", row.get("Ticker", "")),
                "ex_date": row["Ex-Date"],
                "action_type": "dividend",
                "value": float(row.get("Dividend", row.get("Amount", 0))),
            })
    except Exception as e:
        print(f"    Warning: could not load dividends: {e}")

    # Bonus
    try:
        bonus = pd.read_csv(cfg.bonus_file)
        bonus["Ex-Date"] = pd.to_datetime(bonus["Ex-Date"])
        for _, row in bonus.iterrows():
            records.append({
                "ticker": row.get("Symbol", row.get("Ticker", "")),
                "ex_date": row["Ex-Date"],
                "action_type": "bonus",
                "value": float(row.get("Ratio", 1.0)),
            })
    except Exception as e:
        print(f"    Warning: could not load bonus: {e}")

    # Splits
    try:
        splits = pd.read_csv(cfg.splits_file)
        splits["Ex-Date"] = pd.to_datetime(splits["Ex-Date"])
        for _, row in splits.iterrows():
            records.append({
                "ticker": row.get("Symbol", row.get("Ticker", "")),
                "ex_date": row["Ex-Date"],
                "action_type": "split",
                "value": float(row.get("Ratio", row.get("Split Ratio", 2.0))),
            })
    except Exception as e:
        print(f"    Warning: could not load splits: {e}")

    if not records:
        return pd.DataFrame(columns=["ticker", "ex_date", "action_type", "value"])

    df = pd.DataFrame(records)
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.date
    return df


# ═══════════════════════════════════════════════════════════════════════════
# HANDLER
# ═══════════════════════════════════════════════════════════════════════════

class SignalCorpActionHandler:
    """
    Check and handle corporate actions for equity trades.

    Mirrors the portfolio backtester's logic:
      • Small dividend → log only (no trade impact for futures)
      • Large dividend / bonus / split → exit trade, return for re-entry

    Parameters
    ----------
    cfg             : backtest config
    corp_actions_df : loaded corp actions DataFrame
    data_fetcher    : data layer (for price lookups at exit)
    """

    LARGE_DIV_THRESHOLD = 0.02  # 2% of stock price

    def __init__(
        self,
        cfg: SignalBacktestConfig,
        corp_actions_df: pd.DataFrame,
        data_fetcher: SignalDataFetcher,
    ):
        self.cfg = cfg
        self.corp_df = corp_actions_df
        self.data = data_fetcher

        # Pre-index by (ticker, ex_date) for fast lookup
        self._action_index: Dict[tuple, List[Dict]] = {}
        for _, row in self.corp_df.iterrows():
            key = (row["ticker"], row["ex_date"])
            self._action_index.setdefault(key, []).append(row.to_dict())

    def check_and_handle(
        self,
        open_trades: List[Trade],
        current_date,
    ) -> Tuple[List[Dict[str, Any]], List[Trade]]:
        """
        Check all open equity trades for corp actions on *current_date*.

        Returns
        -------
        log_entries      : list of corp-action log dicts
        trades_to_reenter: list of Trade objects that were force-exited
                           and should be re-entered
        """
        log_entries: List[Dict[str, Any]] = []
        trades_to_reenter: List[Trade] = []

        for trade in list(open_trades):
            # Only handle equity (CASH) trades
            if not trade.has_cash_leg:
                continue

            actions = self._action_index.get(
                (trade.ticker, current_date), []
            )
            if not actions:
                continue

            for action in actions:
                action_type = action["action_type"]
                value = action["value"]

                if action_type == "dividend":
                    # Check if large dividend
                    ref_price = trade.anchor_entry_price
                    if ref_price > 0 and value / ref_price >= self.LARGE_DIV_THRESHOLD:
                        log_entries.append({
                            "trade_id": trade.trade_id,
                            "ticker": trade.ticker,
                            "date": current_date,
                            "action": "LARGE_DIVIDEND",
                            "value": value,
                            "pct_of_price": value / ref_price * 100,
                        })
                        trades_to_reenter.append(trade)
                    else:
                        log_entries.append({
                            "trade_id": trade.trade_id,
                            "ticker": trade.ticker,
                            "date": current_date,
                            "action": "SMALL_DIVIDEND",
                            "value": value,
                        })

                elif action_type in ("bonus", "split"):
                    log_entries.append({
                        "trade_id": trade.trade_id,
                        "ticker": trade.ticker,
                        "date": current_date,
                        "action": action_type.upper(),
                        "value": value,
                    })
                    trades_to_reenter.append(trade)

        return log_entries, trades_to_reenter
