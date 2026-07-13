"""Metrics and tabulation utilities for simulation results."""

import numpy as np
import pandas as pd


def compute_summary_stats(
    terminal_profits: np.ndarray,
    final_inventories: np.ndarray,
) -> dict:
    """
    Compute summary statistics for a single simulation run.

    Parameters
    ----------
    terminal_profits : np.ndarray, shape (N,)
        Terminal wealth X_T + q_T * S_T for each Monte Carlo path.
    final_inventories : np.ndarray, shape (N,)
        Final inventory q_T for each path.

    Returns
    -------
    dict with keys
        'mean_profit' : float — mean terminal profit across paths.
        'std_profit'  : float — standard deviation of terminal profits.
        'mean_inv'    : float — mean final inventory.
        'std_inv'     : float — standard deviation of final inventories.
    """
    return {
        "mean_profit": float(np.mean(terminal_profits)),
        "std_profit":  float(np.std(terminal_profits)),
        "mean_inv":    float(np.mean(final_inventories)),
        "std_inv":     float(np.std(final_inventories)),
    }


def build_results_table(results_list: list) -> pd.DataFrame:
    """
    Aggregate a list of :func:`~src.simulator.simulate_paths` result dicts
    into a summary DataFrame.

    Parameters
    ----------
    results_list : list of dict
        Each element is the dictionary returned by ``simulate_paths``.

    Returns
    -------
    pd.DataFrame
        One row per simulation run with columns:
        ``gamma``, ``strategy``, ``spread_mode``, ``fill_mode``,
        ``psi``, ``mean_profit``, ``std_profit``, ``mean_inv``, ``std_inv``.

        The ``psi`` column stores the scalar spread for ``'table_faithful'``
        runs and the mean spread for ``'equation_faithful'`` runs.
    """
    rows = []
    for res in results_list:
        stats = compute_summary_stats(res["terminal_profits"], res["final_inventories"])

        # Represent psi as a scalar for tabulation
        psi_val = res["psi"]
        if isinstance(psi_val, np.ndarray):
            psi_scalar = float(psi_val.mean())
        else:
            psi_scalar = float(psi_val)

        rows.append(
            {
                "gamma":       res["gamma"],
                "strategy":    res["strategy"],
                "spread_mode": res["spread_mode"],
                "fill_mode":   res["fill_mode"],
                "psi":         psi_scalar,
                **stats,
            }
        )

    return pd.DataFrame(rows)
