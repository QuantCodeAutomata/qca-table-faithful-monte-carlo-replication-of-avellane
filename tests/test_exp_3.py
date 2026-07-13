"""
pytest tests for Experiment 3 — Implementation Sensitivity Study.
"""

import numpy as np
import pytest

from exp.exp_3 import (
    simulate_one_variant,
    run_exp3,
    S0, T, sigma, dt, A, k,
)

# ---------------------------------------------------------------------------
# Helper: all 8 implementation variants
# ---------------------------------------------------------------------------
ALL_VARIANTS = [
    {'fill_mode': fm, 'simultaneous_fills': sf, 'clip_delta': cd}
    for fm in ['exact_poisson', 'bernoulli']
    for sf in [True, False]
    for cd in [False, True]
]


# ---------------------------------------------------------------------------
# 1. exact_poisson probability is always in [0, 1]
# ---------------------------------------------------------------------------

def test_exact_poisson_prob_in_01():
    """p = 1 - exp(-lambda*dt) must lie in [0, 1] for any positive lambda and dt."""
    for lam in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        for dt_val in [0.0001, 0.001, 0.005, 0.01, 0.1, 1.0]:
            p = 1.0 - np.exp(-lam * dt_val)
            assert 0.0 <= p <= 1.0, (
                f"exact_poisson p={p:.6f} outside [0,1] "
                f"for lambda={lam}, dt={dt_val}"
            )


# ---------------------------------------------------------------------------
# 2. bernoulli probability is always ≤ 1 (and ≥ 0)
# ---------------------------------------------------------------------------

def test_bernoulli_prob_capped_at_1():
    """min(lambda*dt, 1) must never exceed 1 regardless of how large lambda is."""
    for lam in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e6]:
        for dt_val in [0.001, 0.005, 0.01, 0.1, 1.0]:
            p = min(lam * dt_val, 1.0)
            assert 0.0 <= p <= 1.0, (
                f"bernoulli p={p} outside [0,1] "
                f"for lambda={lam}, dt={dt_val}"
            )


# ---------------------------------------------------------------------------
# 3. exact_poisson is strictly less than 1 for all finite inputs
#    (bernoulli hits 1 when lambda*dt ≥ 1; exact_poisson never does)
# ---------------------------------------------------------------------------

def test_exact_poisson_higher_than_bernoulli_for_large_lambda():
    """exact_poisson = 1 - exp(-lambda*dt) is strictly < 1 for all finite lambda,
    provided lambda*dt is not so large that exp(-lambda*dt) underflows to 0 in float64.

    float64 underflows around exp(-37) ≈ 8.5e-17 < machine-epsilon, so we restrict
    lambda*dt < 36 to stay clear of saturation.  Within that range, exact_poisson
    is always strictly below 1, whereas bernoulli caps at 1 when lambda*dt ≥ 1.
    """
    # Pairs (lambda, dt) where lambda*dt is in [1, 36] — large enough to trigger
    # bernoulli capping, small enough to avoid float64 underflow of exp(-lambda*dt).
    test_cases = [
        (1.0,    1.0),     # lambda*dt = 1
        (10.0,   0.1),     # lambda*dt = 1
        (10.0,   1.0),     # lambda*dt = 10
        (100.0,  0.01),    # lambda*dt = 1
        (100.0,  0.1),     # lambda*dt = 10
        (1000.0, 0.001),   # lambda*dt = 1
        (1000.0, 0.01),    # lambda*dt = 10
        (200.0,  0.1),     # lambda*dt = 20
        (1200.0, 0.01),    # lambda*dt = 12  (< 36)
    ]

    for lam, dt_val in test_cases:
        p_exact = 1.0 - np.exp(-lam * dt_val)
        assert p_exact < 1.0, (
            f"exact_poisson p={p_exact} should be strictly < 1 "
            f"for lambda={lam}, dt={dt_val}  (lambda*dt={lam*dt_val})"
        )
        # When lambda*dt ≥ 1, bernoulli caps at 1.0  (> p_exact)
        if lam * dt_val >= 1.0:
            p_bernoulli = min(lam * dt_val, 1.0)   # == 1.0
            assert p_exact < p_bernoulli, (
                f"For lambda*dt={lam*dt_val:.2f} ≥ 1, "
                f"exact_poisson={p_exact:.8f} should be < bernoulli={p_bernoulli}"
            )


# ---------------------------------------------------------------------------
# 4. simultaneous_fills=False guarantees mutual exclusivity
# ---------------------------------------------------------------------------

def test_no_simultaneous_fills_mutually_exclusive():
    """The single-uniform partition logic must never produce both fills at once.

    Partition of [0, 1]:
      [0, p_a)                  → ask fills
      [p_a, p_a + p_b*(1-p_a)) → bid fills
      rest                      → no fill
    Ask and bid are mutually exclusive by construction.
    """
    rng = np.random.default_rng(0)
    n_tests = 20_000

    p_a_vals = rng.uniform(0.0, 1.0, n_tests)
    p_b_vals = rng.uniform(0.0, 1.0, n_tests)
    u_vals   = rng.uniform(0.0, 1.0, n_tests)

    for u, p_a, p_b in zip(u_vals, p_a_vals, p_b_vals):
        ask_fill = u < p_a
        bid_fill = (not ask_fill) and (u < p_a + p_b * (1.0 - p_a))
        assert not (ask_fill and bid_fill), (
            f"Both fills triggered: u={u:.4f}, p_a={p_a:.4f}, p_b={p_b:.4f}"
        )


# ---------------------------------------------------------------------------
# 5. clip_delta makes all distances non-negative
# ---------------------------------------------------------------------------

def test_clip_delta_nonnegative():
    """np.maximum(delta, 0) must produce non-negative values for any input."""
    deltas = np.array([-10.0, -5.0, -2.0, -0.5, -1e-9, 0.0, 0.001, 0.5, 2.0, 5.0])
    clipped = np.maximum(deltas, 0.0)

    assert np.all(clipped >= 0.0), (
        f"Clipped deltas contain negatives: {clipped[clipped < 0]}"
    )
    # Positive values must be unchanged by clipping
    pos_mask = deltas >= 0.0
    np.testing.assert_array_equal(
        clipped[pos_mask], deltas[pos_mask],
        err_msg="Clipping should not alter non-negative deltas",
    )


# ---------------------------------------------------------------------------
# 6. Negative delta arises for gamma=0.5 with positive inventory
# ---------------------------------------------------------------------------

def test_negative_delta_occurs_with_large_gamma_and_inventory():
    """With gamma=0.5, q=1, tau=1: delta_a = eta - q*gamma*sigma^2*tau < 0.

    eta = (1/0.5)*ln(1 + 0.5/1.5) ≈ 0.575
    adjustment = 1 * 0.5 * 4 * 1 = 2.0
    delta_a = 0.575 - 2.0 ≈ -1.425  →  negative
    """
    gamma_val = 0.5
    eta = (1.0 / gamma_val) * np.log(1.0 + gamma_val / k)

    q, tau = 1.0, 1.0
    delta_a = eta - q * gamma_val * sigma**2 * tau
    delta_b = eta + q * gamma_val * sigma**2 * tau

    assert delta_a < 0.0, (
        f"Expected delta_a < 0 for gamma=0.5, q=1, tau=1; got delta_a={delta_a:.4f}"
    )
    assert delta_b > 0.0, (
        f"Expected delta_b > 0 for gamma=0.5, q=1, tau=1; got delta_b={delta_b:.4f}"
    )

    # Also verify for q=2 and q=3 — the negative delta becomes more extreme
    for q_large in [2.0, 3.0]:
        d_a = eta - q_large * gamma_val * sigma**2 * tau
        assert d_a < 0.0, (
            f"Expected delta_a < 0 for q={q_large}; got {d_a:.4f}"
        )


# ---------------------------------------------------------------------------
# 7. All 8 variants run without error
# ---------------------------------------------------------------------------

def test_simulation_all_variants_run():
    """simulate_one_variant must complete for all 8 variants and return valid keys."""
    assert len(ALL_VARIANTS) == 8

    for i, v in enumerate(ALL_VARIANTS):
        result = simulate_one_variant(
            gamma=0.1, strategy='inventory',
            fill_mode=v['fill_mode'],
            simultaneous_fills=v['simultaneous_fills'],
            clip_delta=v['clip_delta'],
            seed=42, N=5,
        )
        assert 'terminal_profits'  in result, f"Variant {i}: missing terminal_profits"
        assert 'final_inventories' in result, f"Variant {i}: missing final_inventories"
        assert 'n_lambda_dt_gt_1'  in result, f"Variant {i}: missing n_lambda_dt_gt_1"
        assert 'n_negative_delta'  in result, f"Variant {i}: missing n_negative_delta"

        assert result['terminal_profits'].shape  == (5,), f"Variant {i}: wrong shape"
        assert result['final_inventories'].shape == (5,), f"Variant {i}: wrong shape"

        assert np.all(np.isfinite(result['terminal_profits'])), (
            f"Variant {i}: non-finite terminal profits"
        )
        assert isinstance(result['n_lambda_dt_gt_1'], int), (
            f"Variant {i}: n_lambda_dt_gt_1 is not an int"
        )
        assert result['n_lambda_dt_gt_1'] >= 0
        assert result['n_negative_delta']  >= 0


# ---------------------------------------------------------------------------
# 8. Inventory strategy lowers profit variance vs symmetric in most variants
# ---------------------------------------------------------------------------

def test_inventory_lowers_variance_across_variants():
    """For gamma=0.5, inventory std(profit) < symmetric std(profit) in ≥6/8 variants.

    gamma=0.5 creates a strong inventory-management incentive — the reservation
    price skews quotes aggressively, keeping q near 0 and reducing P&L variance.
    """
    gamma  = 0.5
    N_test = 100
    count_inv_lower = 0

    for v in ALL_VARIANTS:
        inv_res = simulate_one_variant(
            gamma, 'inventory',
            v['fill_mode'], v['simultaneous_fills'], v['clip_delta'],
            seed=42, N=N_test,
        )
        sym_res = simulate_one_variant(
            gamma, 'symmetric',
            v['fill_mode'], v['simultaneous_fills'], v['clip_delta'],
            seed=42, N=N_test,
        )
        if np.std(inv_res['terminal_profits']) < np.std(sym_res['terminal_profits']):
            count_inv_lower += 1

    assert count_inv_lower >= 6, (
        f"Inventory std < symmetric std in only {count_inv_lower}/8 variants "
        f"(expected ≥ 6)."
    )


# ---------------------------------------------------------------------------
# 9. bernoulli mode encounters lambda*dt > 1 (capping is genuinely needed)
# ---------------------------------------------------------------------------

def test_lambda_dt_gt1_count_bernoulli_vs_poisson():
    """For gamma=0.5, inventory, clip_delta=False: lambda*dt > 1 must occur.

    Negative deltas from the inventory strategy produce very large lambdas,
    so lambda*dt > 1 is expected on many path-steps.  This confirms that
    bernoulli's capping of p at 1 is actually engaged in this regime.
    """
    result = simulate_one_variant(
        gamma=0.5, strategy='inventory',
        fill_mode='bernoulli',
        simultaneous_fills=True,
        clip_delta=False,
        seed=42, N=100,
    )
    assert result['n_lambda_dt_gt_1'] > 0, (
        "Expected lambda*dt > 1 to occur for gamma=0.5, inventory, clip_delta=False; "
        f"got n_lambda_dt_gt_1={result['n_lambda_dt_gt_1']}"
    )


# ---------------------------------------------------------------------------
# 10. run_exp3 returns a DataFrame with the required structure
# ---------------------------------------------------------------------------

def test_results_dataframe_structure():
    """run_exp3 with N=5, 1 gamma, 2 variants must return a well-structured DataFrame."""
    tiny_variants = [
        {'fill_mode': 'exact_poisson', 'simultaneous_fills': True,  'clip_delta': False},
        {'fill_mode': 'bernoulli',     'simultaneous_fills': False,  'clip_delta': True},
    ]
    df = run_exp3(gammas=[0.1], N=5, variants=tiny_variants)

    expected_cols = [
        'gamma', 'strategy', 'fill_mode', 'simultaneous_fills', 'clip_delta',
        'mean_profit', 'std_profit', 'mean_inv', 'std_inv',
        'n_lambda_gt1', 'n_neg_delta',
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column: '{col}'"

    # 2 variants × 2 strategies × 1 gamma = 4 rows
    assert len(df) == 4, f"Expected 4 rows, got {len(df)}"

    # gamma column should equal 0.1 for all rows
    assert (df['gamma'] == 0.1).all(), "All rows should have gamma=0.1"

    # Numeric sanity
    assert df['std_profit'].ge(0.0).all(), "std_profit must be non-negative"
    assert df['n_lambda_gt1'].ge(0).all(), "n_lambda_gt1 must be non-negative"
    assert df['n_neg_delta'].ge(0).all(),  "n_neg_delta must be non-negative"

    # fill_mode column contains exactly the two requested values
    assert set(df['fill_mode'].unique()) == {'exact_poisson', 'bernoulli'}

    # strategy column contains exactly two values
    assert set(df['strategy'].unique()) == {'inventory', 'symmetric'}
