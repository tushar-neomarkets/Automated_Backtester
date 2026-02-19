"""
Parameter-sweep runner.

Generates a Cartesian product of parameter values and runs one
``BacktestEngine`` per combination.  Results are collected into a
consolidated summary.
"""

from __future__ import annotations

import time
from itertools import product
from typing import Dict, List, Any, Callable

from tqdm import tqdm

from backtest.config import StrategyParams


def generate_param_grid(
    grid: Dict[str, List[Any]],
) -> List[StrategyParams]:
    """
    Expand a parameter grid dict into a list of ``StrategyParams``.

    Keys must match ``StrategyParams`` field names.  The Cartesian
    product of all value lists is generated.
    """
    sorted_keys = sorted(grid.keys())
    combos = list(product(*[grid[k] for k in sorted_keys]))

    params_list = []
    for values in combos:
        kw = dict(zip(sorted_keys, values))
        params_list.append(StrategyParams(**kw))

    return params_list


def run_sweep(
    params_list: List[StrategyParams],
    engine_factory: Callable[[StrategyParams, int], Any],
) -> List[Dict[str, Any]]:
    """
    Run a backtest for every ``StrategyParams`` in the list.

    Parameters
    ----------
    params_list    : list of parameter sets to sweep over
    engine_factory : callable ``(params, run_id) → result_dict``
                     The caller is responsible for constructing and
                     running the ``BacktestEngine`` inside this callable.

    Returns
    -------
    list of result dicts (one per successful run)
    """
    all_results: List[Dict[str, Any]] = []
    start_time = time.time()

    for i, params in enumerate(
        tqdm(params_list, desc="Running Backtests")
    ):
        run_id = i + 1
        try:
            result = engine_factory(params, run_id)
            all_results.append(result)
        except Exception as exc:
            print(f"\n  ERROR in run {run_id}: {exc}")
            continue

    elapsed = time.time() - start_time
    print(
        f"\nSweep complete: {len(all_results)}/{len(params_list)} "
        f"runs succeeded in {elapsed:.1f}s"
    )

    return all_results
