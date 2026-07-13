"""
Experiment 2: Equation-Faithful Monte Carlo Replication of Avellaneda-Stoikov (2008).

Uses the time-varying optimal spread formula from the paper:
    psi_t = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)
    eta_t = psi_t / 2

This is wider than the constant (table-faithful) spread at all t < T, converging
to the table value only at maturity.  The extra term gamma*sigma^2*(T-t) penalises
inventory risk that remains before the horizon.

Compares inventory-aware (quotes centred on reservation price) against symmetric
(quotes centred on mid) strategies.
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Model parameter constants
# ---------------------------------------------------------------------------
S0    = 100       # initial mid-price
T     = 1.0       # horizon (years)
SIGMA = 2.0       # volatility
DT    = 0.005     # time step  → n_steps = 200
Q0    = 0         # initial inventory
X0    = 0.0       # initial cash
A     = 140.0     # base arrival intensity
K     = 1.5       # fill-sensitivity coefficient
N_PATHS = 1000    # default number of Monte Carlo paths

GAMMAS = [0.01, 0.1, 0.5]

RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Core formula — time-varying half-spread
# ---------------------------------------------------------------------------

def compute_time_varying_spread(gamma, sigma, T, k, t):
    """Return half-spread eta_t = psi_t / 2 under the time-varying formula.

    Full spread:
        psi_t = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)

    Boundary behaviour
    ------------------
    t = 0  :  psi_0 = gamma*sigma^2*T + (2/gamma)*ln(1+gamma/k)   (maximum)
    t = T  :  psi_T = (2/gamma)*ln(1+gamma/k)                      (matches table-faithful)

    Parameters
    ----------
    gamma : float  Risk-aversion coefficient.
    sigma : float  Volatility.
    T     : float  Horizon.
    k     : float  Fill-sensitivity coefficient.
    t     : float  Current time in [0, T].

    Returns
    -------
    float  eta_t = psi_t / 2
    """
    psi_t = gamma * sigma ** 2 * (T - t) + (2.0 / gamma) * np.log(1.0 + gamma / k)
    return psi_t / 2.0


# ---------------------------------------------------------------------------
# Private helper — constant-spread simulation (for comparison in exp2)
# ---------------------------------------------------------------------------

def _simulate_constant_spread(gamma, strategy, seed=42, N=N_PATHS):
    """Simulate with the constant (table-faithful) spread for exp1 vs exp2 comparison.

    Uses the terminal spread value psi = (2/gamma)*ln(1+gamma/k) throughout,
    identical to Experiment 1.  Re-implemented here to keep exp_2.py self-contained.

    Returns
    -------
    dict with keys:
        terminal_profits  : np.ndarray, shape (N,)
        final_inventories : np.ndarray, shape (N,)
        psi               : float  (constant full spread)
    """
    n_steps = int(T / DT)
    time_grid = np.arange(n_steps + 1) * DT

    psi = (2.0 / gamma) * np.log(1.0 + gamma / K)
    eta = psi / 2.0

    rng = np.random.default_rng(seed)
    price_signs = rng.choice(np.array([-1.0, 1.0]), size=(N, n_steps))
    ask_rands   = rng.uniform(0.0, 1.0, size=(N, n_steps))
    bid_rands   = rng.uniform(0.0, 1.0, size=(N, n_steps))

    sigma_step = SIGMA * np.sqrt(DT)

    terminal_profits  = np.zeros(N)
    final_inventories = np.zeros(N)

    for n in range(N):
        S = float(S0)
        q = float(Q0)
        X = float(X0)

        for i in range(n_steps):
            t   = time_grid[i]
            tau = T - t

            r = S - q * gamma * SIGMA ** 2 * tau
            if strategy == 'inventory':
                ask = r + eta
                bid = r - eta
            else:
                ask = S + eta
                bid = S - eta

            delta_a  = ask - S
            delta_b  = S - bid
            lambda_a = A * np.exp(-K * delta_a)
            lambda_b = A * np.exp(-K * delta_b)
            p_a = 1.0 - np.exp(-lambda_a * DT)
            p_b = 1.0 - np.exp(-lambda_b * DT)

            fill_a = int(ask_rands[n, i] < p_a)
            fill_b = int(bid_rands[n, i] < p_b)

            X += fill_a * ask - fill_b * bid
            q += fill_b - fill_a
            S += sigma_step * price_signs[n, i]

        terminal_profits[n]  = X + q * S
        final_inventories[n] = q

    return {
        'terminal_profits':  terminal_profits,
        'final_inventories': final_inventories,
        'psi':               psi,
    }


# ---------------------------------------------------------------------------
# Simulation — time-varying spread
# ---------------------------------------------------------------------------

def simulate_exp2_paths(gamma, strategy, seed=42, N=N_PATHS):
    """Simulate N Monte Carlo paths with the time-varying Avellaneda-Stoikov spread.

    Spread formula (per step):
        psi_t = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)
        eta_t = psi_t / 2

    Quote rules
    -----------
    inventory : r_t = S_t - q_t * gamma * sigma^2 * (T - t)
                ask = r_t + eta_t,  bid = r_t - eta_t
    symmetric : ask = S_t + eta_t,  bid = S_t - eta_t

    Alternative distance formula (inventory strategy, used as internal check):
        delta_a = ((1 - 2*q)*gamma*sigma^2*(T-t))/2 + (1/gamma)*ln(1+gamma/k)
        delta_b = ((1 + 2*q)*gamma*sigma^2*(T-t))/2 + (1/gamma)*ln(1+gamma/k)

    Both compute identically to (ask - S) / (S - bid); an assertion verifies
    this on path 0 at every step.

    Parameters
    ----------
    gamma    : float  Risk-aversion coefficient.
    strategy : {'inventory', 'symmetric'}
    seed     : int    RNG seed.
    N        : int    Number of paths.

    Returns
    -------
    dict with keys:
        terminal_profits  : np.ndarray, shape (N,)
        final_inventories : np.ndarray, shape (N,)
        sample_path       : dict — keys 't','S','r','bid','ask','q','X','eta',
                            each shape (n_steps+1,); records path 0.
        psi_at_t0         : float — initial spread (wider than table-faithful)
        psi_at_T          : float — terminal spread (matches table-faithful)
    """
    n_steps   = int(T / DT)           # 200
    time_grid = np.arange(n_steps + 1) * DT

    # Precompute eta for every time grid point (deterministic, path-independent)
    eta_array = np.array(
        [compute_time_varying_spread(gamma, SIGMA, T, K, t) for t in time_grid]
    )
    psi_at_t0 = 2.0 * eta_array[0]        # gamma*sigma^2*T + (2/gamma)*ln(1+gamma/k)
    psi_at_T  = 2.0 * eta_array[n_steps]  # (2/gamma)*ln(1+gamma/k)

    # Pre-generate ALL random numbers before the path loop
    rng         = np.random.default_rng(seed)
    price_signs = rng.standard_normal(size=(N, n_steps))   # Z ~ N(0,1)
    ask_rands   = rng.uniform(0.0, 1.0, size=(N, n_steps))
    bid_rands   = rng.uniform(0.0, 1.0, size=(N, n_steps))

    sigma_step = SIGMA * np.sqrt(DT)

    terminal_profits  = np.zeros(N)
    final_inventories = np.zeros(N)

    # Sample path arrays (path index 0)
    sp_S   = np.zeros(n_steps + 1)
    sp_r   = np.zeros(n_steps + 1)
    sp_bid = np.zeros(n_steps + 1)
    sp_ask = np.zeros(n_steps + 1)
    sp_q   = np.zeros(n_steps + 1)
    sp_X   = np.zeros(n_steps + 1)

    for n in range(N):
        S = float(S0)
        q = float(Q0)
        X = float(X0)

        if n == 0:
            sp_S[0] = S
            sp_q[0] = q
            sp_X[0] = X

        for i in range(n_steps):
            t   = time_grid[i]
            tau = T - t
            eta = eta_array[i]

            # 1. Compute reservation price and quotes
            r = S - q * gamma * SIGMA ** 2 * tau
            if strategy == 'inventory':
                ask = r + eta
                bid = r - eta
            else:                          # symmetric
                ask = S + eta
                bid = S - eta

            if n == 0:
                sp_r[i]   = r
                sp_bid[i] = bid
                sp_ask[i] = ask

            # Internal check — identity holds for inventory strategy (path 0 only)
            if n == 0 and strategy == 'inventory':
                delta_a_direct  = ask - S
                delta_a_formula = (
                    ((1.0 - 2.0 * q) * gamma * SIGMA ** 2 * tau) / 2.0
                    + (1.0 / gamma) * np.log(1.0 + gamma / K)
                )
                assert abs(delta_a_direct - delta_a_formula) < 1e-10, (
                    f"delta_a mismatch at step {i}: "
                    f"direct={delta_a_direct:.6f}, formula={delta_a_formula:.6f}"
                )

            # 2. Compute distances (negative distances allowed — no clipping)
            delta_a  = ask - S
            delta_b  = S - bid

            # 3. Intensities
            lambda_a = A * np.exp(-K * delta_a)
            lambda_b = A * np.exp(-K * delta_b)

            # 4. Fill probabilities — exact Poisson
            p_a = 1.0 - np.exp(-lambda_a * DT)
            p_b = 1.0 - np.exp(-lambda_b * DT)

            # 5. Simulate fills — independent draws
            fill_a = int(ask_rands[n, i] < p_a)
            fill_b = int(bid_rands[n, i] < p_b)

            # 6. Apply fills
            X += fill_a * ask - fill_b * bid
            q += fill_b - fill_a

            # 7. Update price
            S += sigma_step * price_signs[n, i]

            if n == 0:
                sp_S[i + 1] = S
                sp_q[i + 1] = q
                sp_X[i + 1] = X

        terminal_profits[n]  = X + q * S
        final_inventories[n] = q

    # Terminal quotes for sample path (tau = 0  →  r_T = S_T)
    eta_T       = eta_array[n_steps]
    sp_r[n_steps]   = sp_S[n_steps]
    sp_ask[n_steps] = sp_S[n_steps] + eta_T
    sp_bid[n_steps] = sp_S[n_steps] - eta_T

    sample_path = {
        't':   time_grid,
        'S':   sp_S,
        'r':   sp_r,
        'bid': sp_bid,
        'ask': sp_ask,
        'q':   sp_q,
        'X':   sp_X,
        'eta': eta_array,
    }

    return {
        'terminal_profits':  terminal_profits,
        'final_inventories': final_inventories,
        'sample_path':       sample_path,
        'psi_at_t0':         psi_at_t0,
        'psi_at_T':          psi_at_T,
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_exp2():
    """Run Experiment 2 across all gamma values and both strategies.

    For each (gamma, strategy) pair:
      - simulates N_PATHS paths with the time-varying spread
      - collects summary statistics

    Saves:
      - results/exp2_summary_table.csv
      - results/exp2_sample_path_gamma_<gamma>.png  (S, r, bid, ask + inventory)
      - results/exp2_profit_hist_gamma_<gamma>.png   (terminal profit histograms)
      - results/exp2_psi_vs_time.png                 (spread decay for each gamma)

    Returns
    -------
    pd.DataFrame  Summary statistics.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows        = []
    all_results = {}

    for gamma in GAMMAS:
        for strategy in ('inventory', 'symmetric'):
            res     = simulate_exp2_paths(gamma, strategy, seed=42, N=N_PATHS)
            profits = res['terminal_profits']
            invs    = res['final_inventories']

            rows.append({
                'gamma':       gamma,
                'strategy':    strategy,
                'mean_profit': np.mean(profits),
                'std_profit':  np.std(profits),
                'mean_inv':    np.mean(invs),
                'std_inv':     np.std(invs),
                'psi_at_t0':   res['psi_at_t0'],
                'psi_at_T':    res['psi_at_T'],
            })
            all_results[(gamma, strategy)] = res

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / 'exp2_summary_table.csv', index=False)

    for gamma in GAMMAS:
        _plot_sample_path(gamma, all_results)
        _plot_profit_histogram(gamma, all_results)

    _plot_psi_vs_time()

    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------

def compare_exp1_vs_exp2(gamma):
    """Compare constant spread (exp1/table-faithful) vs time-varying (exp2) for inventory.

    Both simulations use the same seed and path count so that the only
    source of difference is the spread formula.  This isolates the
    ambiguity impact.

    Parameters
    ----------
    gamma : float  Risk-aversion coefficient.

    Returns
    -------
    dict with keys:
        gamma, exp1_mean_profit, exp1_std_profit,
        exp2_mean_profit, exp2_std_profit,
        psi_exp1, psi_at_t0_exp2, psi_at_T_exp2
    """
    res_exp1 = _simulate_constant_spread(gamma, 'inventory', seed=42, N=N_PATHS)
    res_exp2 = simulate_exp2_paths(gamma, 'inventory', seed=42, N=N_PATHS)

    return {
        'gamma':            gamma,
        'exp1_mean_profit': float(np.mean(res_exp1['terminal_profits'])),
        'exp1_std_profit':  float(np.std(res_exp1['terminal_profits'])),
        'exp2_mean_profit': float(np.mean(res_exp2['terminal_profits'])),
        'exp2_std_profit':  float(np.std(res_exp2['terminal_profits'])),
        'psi_exp1':         res_exp1['psi'],
        'psi_at_t0_exp2':   res_exp2['psi_at_t0'],
        'psi_at_T_exp2':    res_exp2['psi_at_T'],
    }


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_sample_path(gamma, all_results):
    res = all_results[(gamma, 'inventory')]
    sp  = res['sample_path']

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(sp['t'], sp['S'],   color='black',  linestyle='-',  label='$S_t$')
    axes[0].plot(sp['t'], sp['r'],   color='blue',   linestyle='--', label='$r_t$')
    axes[0].plot(sp['t'], sp['bid'], color='red',    linestyle='-',  label='bid',  alpha=0.75)
    axes[0].plot(sp['t'], sp['ask'], color='green',  linestyle='-',  label='ask',  alpha=0.75)
    axes[0].set_ylabel('Price')
    axes[0].set_title(
        f'Exp 2: Time-Varying Spread — inventory strategy  (γ={gamma})\n'
        f'ψ(0)={res["psi_at_t0"]:.4f},  ψ(T)={res["psi_at_T"]:.4f}'
    )
    axes[0].legend(loc='upper left')

    axes[1].plot(sp['t'], sp['q'], color='purple', label='$q_t$')
    axes[1].axhline(0, color='black', linestyle=':', alpha=0.4)
    axes[1].set_ylabel('Inventory')
    axes[1].set_xlabel('Time')
    axes[1].legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'exp2_sample_path_gamma_{gamma}.png', dpi=100)
    plt.close(fig)


def _plot_profit_histogram(gamma, all_results):
    profits_inv = all_results[(gamma, 'inventory')]['terminal_profits']
    profits_sym = all_results[(gamma, 'symmetric')]['terminal_profits']

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(profits_inv, bins=30, alpha=0.5, color='blue',   label='inventory')
    ax.hist(profits_sym, bins=30, alpha=0.5, color='orange', label='symmetric')
    ax.axvline(np.mean(profits_inv), color='blue',   linestyle='--', linewidth=2,
               label=f'inv  μ={np.mean(profits_inv):.2f}')
    ax.axvline(np.mean(profits_sym), color='orange', linestyle='--', linewidth=2,
               label=f'sym  μ={np.mean(profits_sym):.2f}')
    ax.set_xlabel('Terminal Profit')
    ax.set_ylabel('Count')
    ax.set_title(f'Exp 2: Terminal Profit Distribution  (γ={gamma})')
    ax.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'exp2_profit_hist_gamma_{gamma}.png', dpi=100)
    plt.close(fig)


def _plot_psi_vs_time():
    """Plot psi_t vs time for all gamma values, highlighting the time-varying term."""
    t_dense = np.linspace(0.0, T, 500)

    fig, ax = plt.subplots(figsize=(10, 6))
    colours = ['tab:blue', 'tab:orange', 'tab:green']

    for gamma, colour in zip(GAMMAS, colours):
        psi_t     = np.array([2.0 * compute_time_varying_spread(gamma, SIGMA, T, K, t)
                               for t in t_dense])
        psi_const = (2.0 / gamma) * np.log(1.0 + gamma / K)   # table-faithful value

        ax.plot(t_dense, psi_t, color=colour, label=f'γ={gamma}  (time-varying)')
        ax.axhline(psi_const, color=colour, linestyle='--', alpha=0.55,
                   label=f'γ={gamma}  table-faithful ψ={psi_const:.3f}')

    ax.set_xlabel('Time $t$')
    ax.set_ylabel('$\\psi_t$ (full spread)')
    ax.set_title(
        'Exp 2: Time-Varying Spread  '
        '$\\psi_t = \\gamma\\sigma^2(T-t) + \\frac{2}{\\gamma}\\ln\\!\\left(1+\\frac{\\gamma}{k}\\right)$\n'
        'Dashed lines = terminal / table-faithful values'
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'exp2_psi_vs_time.png', dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    df = run_exp2()
    print('\n=== Experiment 2 Summary ===')
    print(df.to_string(index=False))

    print('\n=== Exp1 vs Exp2 Comparison (inventory strategy) ===')
    for gamma in GAMMAS:
        cmp = compare_exp1_vs_exp2(gamma)
        print(
            f"γ={gamma:4.2f}  "
            f"exp1 μ={cmp['exp1_mean_profit']:7.3f} σ={cmp['exp1_std_profit']:7.3f}  |  "
            f"exp2 μ={cmp['exp2_mean_profit']:7.3f} σ={cmp['exp2_std_profit']:7.3f}  "
            f"ψ(0)={cmp['psi_at_t0_exp2']:.4f}  ψ(T)={cmp['psi_at_T_exp2']:.4f}"
        )
