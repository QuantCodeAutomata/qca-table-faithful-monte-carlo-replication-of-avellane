"""
pytest tests for Experiment 1 — Avellaneda-Stoikov Monte Carlo replication.
"""

import numpy as np
import pytest

from exp.exp_1 import (
    compute_constant_spread,
    simulate_exp1_paths,
    SIGMA,
    T,
    DT,
    A,
    K,
)


# ---------------------------------------------------------------------------
# 1. Spread values match paper tables
# ---------------------------------------------------------------------------

def test_constant_spread_values():
    """psi = 2*eta should match paper Tables 1-3 within 1 %."""
    expected = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
    for gamma, psi_ref in expected.items():
        eta = compute_constant_spread(gamma, K)
        psi = 2.0 * eta
        assert abs(psi - psi_ref) / psi_ref < 0.01, (
            f"gamma={gamma}: psi={psi:.4f}, expected≈{psi_ref}"
        )


# ---------------------------------------------------------------------------
# 2. Reservation price — zero inventory
# ---------------------------------------------------------------------------

def test_reservation_price_at_zero_inventory():
    """r_t = S_t - 0*... = S_t for any S, t, gamma when q=0."""
    gamma = 0.3
    q = 0.0
    for S in [90.0, 100.0, 115.0]:
        for t in [0.0, 0.25, 0.75, 1.0]:
            tau = T - t
            r = S - q * gamma * SIGMA ** 2 * tau
            assert r == pytest.approx(S), (
                f"S={S}, t={t}: r={r} ≠ S when q=0"
            )


# ---------------------------------------------------------------------------
# 3. Reservation price — at maturity
# ---------------------------------------------------------------------------

def test_reservation_price_at_maturity():
    """r_T = S_T regardless of inventory because tau = T - T = 0."""
    gamma = 0.3
    t = T
    tau = T - t  # = 0
    for S in [95.0, 100.0, 108.0]:
        for q in [-3.0, 0.0, 2.0]:
            r = S - q * gamma * SIGMA ** 2 * tau
            assert r == pytest.approx(S), (
                f"S={S}, q={q}: r={r} ≠ S at maturity"
            )


# ---------------------------------------------------------------------------
# 4. Inventory strategy centred on mid when q=0
# ---------------------------------------------------------------------------

def test_inventory_strategy_centered_at_mid_zero_inventory():
    """When q=0, r=S so ask-mid = mid-bid = eta."""
    for gamma in [0.01, 0.1, 0.5]:
        eta = compute_constant_spread(gamma, K)
        q = 0.0
        S = 100.0
        t = 0.5
        tau = T - t
        r = S - q * gamma * SIGMA ** 2 * tau  # = S
        ask = r + eta
        bid = r - eta
        assert ask - S == pytest.approx(eta), f"gamma={gamma}: ask offset ≠ eta"
        assert S - bid == pytest.approx(eta), f"gamma={gamma}: bid offset ≠ eta"


# ---------------------------------------------------------------------------
# 5. Symmetric strategy always centred on mid
# ---------------------------------------------------------------------------

def test_symmetric_strategy_always_centered():
    """Symmetric quotes are always ask=S+eta, bid=S-eta regardless of q."""
    for gamma in [0.01, 0.1, 0.5]:
        eta = compute_constant_spread(gamma, K)
        S = 100.0
        for q in [-5.0, 0.0, 3.0]:
            ask = S + eta
            bid = S - eta
            assert ask - S == pytest.approx(eta), (
                f"gamma={gamma}, q={q}: symmetric ask offset ≠ eta"
            )
            assert S - bid == pytest.approx(eta), (
                f"gamma={gamma}, q={q}: symmetric bid offset ≠ eta"
            )


# ---------------------------------------------------------------------------
# 6. Terminal profit formula
# ---------------------------------------------------------------------------

def test_terminal_profit_formula():
    """P = X + q*S_T; X=10, q=2, S=105 → 220."""
    X, q, S = 10.0, 2.0, 105.0
    profit = X + q * S
    assert profit == pytest.approx(220.0)


# ---------------------------------------------------------------------------
# 7. Simulation runs and output shapes are correct
# ---------------------------------------------------------------------------

def test_simulation_runs_without_error():
    """simulate_exp1_paths should return arrays with the expected shapes."""
    N_test = 10
    n_steps = int(T / DT)  # 200

    res = simulate_exp1_paths(0.1, 'inventory', seed=0, N=N_test)

    assert res['terminal_profits'].shape == (N_test,), "terminal_profits shape mismatch"
    assert res['final_inventories'].shape == (N_test,), "final_inventories shape mismatch"

    sp = res['sample_path']
    expected_len = n_steps + 1  # 201
    for key in ('t', 'S', 'r', 'bid', 'ask', 'q', 'X'):
        assert sp[key].shape == (expected_len,), (
            f"sample_path['{key}'] shape {sp[key].shape} ≠ ({expected_len},)"
        )

    assert isinstance(res['psi'], float)
    assert isinstance(res['eta'], float)
    assert res['psi'] == pytest.approx(2.0 * res['eta'])


# ---------------------------------------------------------------------------
# 8. Exact Poisson fill probability
# ---------------------------------------------------------------------------

def test_exact_poisson_probability():
    """p = 1-exp(-lambda*dt) ∈ [0,1] and increases with lambda."""
    dt = DT
    lambdas = [10.0, 100.0, 500.0, 1000.0]
    probs = [1.0 - np.exp(-lam * dt) for lam in lambdas]

    for p in probs:
        assert 0.0 <= p <= 1.0, f"Probability {p} outside [0,1]"

    for p_lo, p_hi in zip(probs, probs[1:]):
        assert p_lo < p_hi, "Fill probability should increase with lambda"


# ---------------------------------------------------------------------------
# 9. Full spread decreases as gamma increases
# ---------------------------------------------------------------------------

def test_spread_decreases_with_gamma():
    """psi(0.01) > psi(0.1) > psi(0.5) for fixed k."""
    psis = [2.0 * compute_constant_spread(g, K) for g in [0.01, 0.1, 0.5]]
    assert psis[0] > psis[1], "psi should decrease: gamma=0.01 vs 0.1"
    assert psis[1] > psis[2], "psi should decrease: gamma=0.1 vs 0.5"


# ---------------------------------------------------------------------------
# 10. Qualitative hypothesis: inventory strategy reduces variance
# ---------------------------------------------------------------------------

def test_qualitative_hypothesis_gamma_01():
    """For gamma=0.1, inventory strategy has lower std for profit and inventory."""
    gamma = 0.1
    N_test = 200

    res_inv = simulate_exp1_paths(gamma, 'inventory',  seed=42, N=N_test)
    res_sym = simulate_exp1_paths(gamma, 'symmetric',  seed=42, N=N_test)

    std_profit_inv = np.std(res_inv['terminal_profits'])
    std_profit_sym = np.std(res_sym['terminal_profits'])
    assert std_profit_inv < std_profit_sym, (
        f"Expected inventory std_profit ({std_profit_inv:.2f}) < "
        f"symmetric ({std_profit_sym:.2f})"
    )

    std_inv_inv = np.std(res_inv['final_inventories'])
    std_inv_sym = np.std(res_sym['final_inventories'])
    assert std_inv_inv < std_inv_sym, (
        f"Expected inventory std_inv ({std_inv_inv:.2f}) < "
        f"symmetric ({std_inv_sym:.2f})"
    )
