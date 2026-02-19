"""
Portfolio weighting schemes.

Given a signal DataFrame for a single rebalance date, split tickers into
long/short candidates and assign per-stock weights that sum to 1.0
within each side.
"""

from __future__ import annotations

import pandas as pd


def apply_equal_weight(
    signals_today: pd.DataFrame,
    top_long: int,
    top_short: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select top/bottom tickers by signal and assign equal weights.

    Parameters
    ----------
    signals_today : rows for a single rebalance date, sorted by signal desc
    top_long      : number of long candidates (highest signal)
    top_short     : number of short candidates (lowest signal)

    Returns
    -------
    (long_candidates, short_candidates)  — each with an added ``weight`` column
    """
    sorted_df = signals_today.sort_values("signal", ascending=False)

    long_cands = sorted_df.head(top_long).copy()
    short_cands = sorted_df.tail(top_short).copy()

    if len(long_cands) > 0:
        long_cands["weight"] = 1.0 / len(long_cands)
    if len(short_cands) > 0:
        short_cands["weight"] = 1.0 / len(short_cands)

    return long_cands, short_cands


def apply_signal_weight(
    signals_today: pd.DataFrame,
    top_long: int,
    top_short: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select top/bottom tickers by signal and assign weights proportional
    to ``|signal|``, normalised to sum to 1.0 within each side.

    Parameters
    ----------
    signals_today : rows for a single rebalance date, sorted by signal desc
    top_long      : number of long candidates (highest signal)
    top_short     : number of short candidates (lowest signal)

    Returns
    -------
    (long_candidates, short_candidates) — each with an added ``weight`` column
    """
    sorted_df = signals_today.sort_values("signal", ascending=False)

    long_cands = sorted_df.head(top_long).copy()
    short_cands = sorted_df.tail(top_short).copy()

    if len(long_cands) > 0:
        abs_sig = long_cands["signal"].abs()
        total = abs_sig.sum()
        long_cands["weight"] = abs_sig / total if total > 0 else 1.0 / len(long_cands)

    if len(short_cands) > 0:
        abs_sig = short_cands["signal"].abs()
        total = abs_sig.sum()
        short_cands["weight"] = abs_sig / total if total > 0 else 1.0 / len(short_cands)

    return long_cands, short_cands


# ── Dispatcher ──────────────────────────────────────────────────────────
WEIGHT_SCHEMES = {
    "equal": apply_equal_weight,
    "signal": apply_signal_weight,
}


def get_weighting_fn(scheme: str):
    """Return the weighting function for the given scheme name."""
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(
            f"Unknown weight scheme '{scheme}'. "
            f"Choose from: {list(WEIGHT_SCHEMES.keys())}"
        )
    return WEIGHT_SCHEMES[scheme]
