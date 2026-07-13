"""
pytest tests for Experiment 2 — Avellaneda-Stoikov Monte Carlo replication
with time-varying spread.
"""

import numpy as np
import pytest

from exp.exp_2 import (
    compute_time_varying_spread,
    simulate_exp2_paths,
    SIGMA,
    T,
    DT,
    K,
    GAMMAS,
)


# ---------------------------------------------------------------------------
# 1. Terminal spread matches the table-faithful (constant) formula
# ---------------------------------------------------------------------------

def test_time_varying_spread_at_maturity():
    """psi_T = (2/gamma)*ln(1+gamma/k) — same as the table-faithful constant value."""
    for gamma in GAMMAS:
        eta_T        = compute_time_varying_spread(gamma, SIGMA, T, K, t=T)
        psi_T        = 2.0 * eta_T
        psi_expected = (2.0 / gamma) * np.log(1.0 + gamma / K)
        assert psi_T == pytest.approx(psi_expected, rel=1e-12), (
            f"gamma={gamma}: psi_T={psi_T:.8f}, expected={psi_expected:.8f}"
        )


# ---------------------------------------------------------------------------
# 2. Initial spread is strictly wider than the constant (table-faithful) spread
# ---------------------------------------------------------------------------

def test_time_varying_spread_at_t0_wider_than_table_faithful():
    """psi(t=0) > psi_table for all gamma > 0 because gamma*sigma^2*T > 0."""
    for gamma in GAMMAS:
        psi_t0    = 2.0 * compute_time_varying_spread(gamma, SIGMA, T, K, t=0.0)
        psi_table = (2.0 / gamma) * np.log(1.0 + gamma / K)
        extra     = gamma * SIGMA ** 2 * T
        assert psi_t0 == pytest.approx(psi_table + extra, rel=1e-12), (
            f"gamma={gamma}: psi(t=0)={psi_t0:.6f}, expected={psi_table + extra:.6f}"
        )
        assert psi_t0 > psi_table, (
            f"gamma={gamma}: psi(t=0)={psi_t0:.6f} should exceed psi_table={psi_table:.6f}"
        )


# ---------------------------------------------------------------------------
# 3. Spread decreases monotonically from t=0 to t=T
# ---------------------------------------------------------------------------

def test_spread_decreases_monotonically_over_time():
    """psi_t is strictly decreasing in t because d(psi)/dt = -gamma*sigma^2 < 0."""
    times = np.linspace(0.0, T, 50)
    for gamma in GAMMAS:
        psi_values = np.array(
            [2.0 * compute_time_varying_spread(gamma, SIGMA, T, K, t) for t in times]
        )
        diffs = np.diff(psi_values)   # each entry should be negative
        assert np.all(diffs < 0), (
            f"gamma={gamma}: spread is not strictly decreasing; "
            f"first non-negative diff at index {np.argwhere(diffs >= 0)[0][0]}"
        )


# ---------------------------------------------------------------------------
# 4. Reservation price equals mid-price at maturity
# ---------------------------------------------------------------------------

def test_reservation_price_converges_to_mid_at_maturity():
    """r_T = S_T - q_T * gamma * sigma^2 * (T-T) = S_T regardless of inventory."""
    gamma = 0.3
    tau   = T - T   # = 0.0
    for S in [95.0, 100.0, 112.0]:
        for q in [-4.0, 0.0, 3.0]:
            r_T = S - q * gamma * SIGMA ** 2 * tau
            assert r_T == pytest.approx(S), (
                f"S={S}, q={q}: r_T={r_T} ≠ S_T at maturity"
            )

    # Also verify via the simulation sample path (path 0, inventory strategy)
    result = simulate_exp2_paths(0.1, 'inventory', seed=42, N=10)
    sp     = result['sample_path']
    assert sp['r'][-1] == pytest.approx(sp['S'][-1], abs=1e-12), (
        f"sample path: r_T={sp['r'][-1]:.6f} ≠ S_T={sp['S'][-1]:.6f}"
    )


# ---------------------------------------------------------------------------
# 5. Alternative distance formula matches direct (ask - S_t)
# ---------------------------------------------------------------------------

def test_alternative_distance_formula_matches_direct():
    """For inventory strategy, delta_a from the formula equals ask_price - S_t at every step."""
    gamma  = 0.1
    result = simulate_exp2_paths(gamma, 'inventory', seed=42, N=10)
    sp     = result['sample_path']

    t_arr   = sp['t']
    S_arr   = sp['S']
    ask_arr = sp['ask']
    q_arr   = sp['q']

    for n in range(len(t_arr)):
        delta_a_direct  = ask_arr[n] - S_arr[n]
        delta_a_formula = (
            ((1.0 - 2.0 * q_arr[n]) * gamma * SIGMA ** 2 * (T - t_arr[n])) / 2.0
            + (1.0 / gamma) * np.log(1.0 + gamma / K)
        )
        np.testing.assert_allclose(
            delta_a_direct, delta_a_formula,
            atol=1e-10,
            err_msg=f"delta_a mismatch at step {n}: "
                    f"direct={delta_a_direct:.10f}, formula={delta_a_formula:.10f}"
        )


# ---------------------------------------------------------------------------
# 6. Simulation output shapes are correct
# ---------------------------------------------------------------------------

def test_simulation_runs_without_error():
    """simulate_exp2_paths returns arrays with the expected shapes for both strategies."""
    N_test  = 10
    n_steps = int(T / DT)    # 200

    for strategy in ('inventory', 'symmetric'):
        result = simulate_exp2_paths(0.1, strategy, seed=0, N=N_test)

        assert result['terminal_profits'].shape  == (N_test,), \
            f"{strategy}: terminal_profits shape mismatch"
        assert result['final_inventories'].shape == (N_test,), \
            f"{strategy}: final_inventories shape mismatch"

        sp            = result['sample_path']
        expected_len  = n_steps + 1   # 201
        for key in ('t', 'S', 'r', 'bid', 'ask', 'q', 'X', 'eta'):
            assert sp[key].shape == (expected_len,), (
                f"{strategy}: sample_path['{key}'] shape {sp[key].shape} ≠ ({expected_len},)"
            )

        assert isinstance(result['psi_at_t0'], float), "psi_at_t0 should be float"
        assert isinstance(result['psi_at_T'],  float), "psi_at_T should be float"
        assert result['psi_at_t0'] > result['psi_at_T'], (
            "psi_at_t0 should exceed psi_at_T"
        )


# ---------------------------------------------------------------------------
# 7. Inventory strategy reduces profit variance (gamma=0.1)
# ---------------------------------------------------------------------------

def test_inventory_reduces_variance_gamma_01():
    """For gamma=0.1, N=200, inventory strategy has lower std(profit) than symmetric."""
    gamma  = 0.1
    N_test = 200

    res_inv = simulate_exp2_paths(gamma, 'inventory',  seed=42, N=N_test)
    res_sym = simulate_exp2_paths(gamma, 'symmetric',  seed=42, N=N_test)

    std_inv = np.std(res_inv['terminal_profits'])
    std_sym = np.std(res_sym['terminal_profits'])

    assert std_inv < std_sym, (
        f"Expected inventory std_profit ({std_inv:.3f}) < symmetric ({std_sym:.3f})"
    )


# ---------------------------------------------------------------------------
# 8. Terminal spread matches the constant-spread (table-faithful) value exactly
# ---------------------------------------------------------------------------

def test_psi_T_matches_table_faithful_psi():
    """For gamma=0.1, psi(t=T) from exp2 equals the exp1 constant spread formula."""
    gamma = 0.1

    psi_table_faithful = (2.0 / gamma) * np.log(1.0 + gamma / K)
    result             = simulate_exp2_paths(gamma, 'inventory', seed=42, N=10)

    assert result['psi_at_T'] == pytest.approx(psi_table_faithful, rel=1e-12), (
        f"psi_at_T={result['psi_at_T']:.8f} ≠ psi_table={psi_table_faithful:.8f}"
    )


# ---------------------------------------------------------------------------
# 9. Explicit numerical check of psi_0 for gamma=0.5
# ---------------------------------------------------------------------------

def test_wider_spread_at_t0():
    """For gamma=0.5, sigma=2, T=1, k=1.5:
       psi_0 = 0.5*4*1 + (2/0.5)*ln(1+0.5/1.5) = 2 + 4*ln(4/3).
    """
    gamma     = 0.5
    expected  = 2.0 + 4.0 * np.log(4.0 / 3.0)   # ≈ 3.1507
    psi_0     = 2.0 * compute_time_varying_spread(gamma, SIGMA, T, K, t=0.0)

    assert psi_0 == pytest.approx(expected, rel=1e-12), (
        f"psi(t=0)={psi_0:.8f}, expected={expected:.8f}"
    )


# ---------------------------------------------------------------------------
# 10. Inventory strategy reduces inventory variability for all gamma values
# ---------------------------------------------------------------------------

def test_qualitative_ranking_preserved():
    """For each gamma, inventory strategy has lower std(final_inventory) than symmetric."""
    N_test = 200

    for gamma in GAMMAS:
        res_inv = simulate_exp2_paths(gamma, 'inventory', seed=42, N=N_test)
        res_sym = simulate_exp2_paths(gamma, 'symmetric', seed=42, N=N_test)

        std_inv = np.std(res_inv['final_inventories'])
        std_sym = np.std(res_sym['final_inventories'])

        assert std_inv < std_sym, (
            f"gamma={gamma}: expected inventory std_q ({std_inv:.3f}) < "
            f"symmetric ({std_sym:.3f})"
        )
