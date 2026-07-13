"""
Experiment 1: Table-Faithful Monte Carlo Replication of Avellaneda-Stoikov (2008).

Uses a constant optimal spread derived analytically:
    psi = (2/gamma) * ln(1 + gamma/k)

Compares an inventory-aware strategy (quotes centred on the reservation price)
against a naive symmetric strategy (quotes centred on mid-price).
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
S0 = 100        # initial mid-price
T = 1.0         # horizon (years)
SIGMA = 2.0     # volatility
DT = 0.005      # time step
Q0 = 0          # initial inventory
X0 = 0.0        # initial cash
A = 140.0       # base arrival intensity
K = 1.5         # fill-sensitivity coefficient
N = 1000        # number of Monte Carlo paths

GAMMAS = [0.01, 0.1, 0.5]

RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Core formula
# ---------------------------------------------------------------------------

def compute_constant_spread(gamma, k):
    """Return half-spread eta = (1/gamma)*ln(1 + gamma/k).

    Full spread psi = 2*eta matches the Avellaneda-Stoikov analytical result:
        psi = (2/gamma) * ln(1 + gamma/k)

    Validation (k=1.5):
        gamma=0.01 → eta ≈ 0.665, psi ≈ 1.33
        gamma=0.1  → eta ≈ 0.645, psi ≈ 1.29
        gamma=0.5  → eta ≈ 0.575, psi ≈ 1.15
    """
    return (1.0 / gamma) * np.log(1.0 + gamma / k)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_exp1_paths(gamma, strategy, seed=42, N=N):
    """Simulate N Monte Carlo paths of the Avellaneda-Stoikov market-making model.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    strategy : {'inventory', 'symmetric'}
        Quote placement rule.
    seed : int
        RNG seed for reproducibility.
    N : int
        Number of paths.

    Returns
    -------
    dict with keys:
        terminal_profits  : np.ndarray, shape (N,)
        final_inventories : np.ndarray, shape (N,)
        sample_path       : dict with arrays of shape (n_steps+1,) for keys
                            't', 'S', 'r', 'bid', 'ask', 'q', 'X'
        psi               : float  (full constant spread)
        eta               : float  (half-spread)
    """
    n_steps = int(T / DT)          # 200
    time_grid = np.arange(n_steps + 1) * DT

    eta = compute_constant_spread(gamma, K)
    psi = 2.0 * eta

    # Pre-generate all random numbers
    rng = np.random.default_rng(seed)
    price_signs = rng.choice(np.array([-1.0, 1.0]), size=(N, n_steps))
    ask_rands = rng.uniform(0.0, 1.0, size=(N, n_steps))
    bid_rands = rng.uniform(0.0, 1.0, size=(N, n_steps))

    terminal_profits = np.zeros(N)
    final_inventories = np.zeros(N)

    # Sample path storage (path index 0)
    sp_S = np.zeros(n_steps + 1)
    sp_r = np.zeros(n_steps + 1)
    sp_bid = np.zeros(n_steps + 1)
    sp_ask = np.zeros(n_steps + 1)
    sp_q = np.zeros(n_steps + 1)
    sp_X = np.zeros(n_steps + 1)

    sigma_step = SIGMA * np.sqrt(DT)

    for n in range(N):
        S = float(S0)
        q = float(Q0)
        X = float(X0)

        if n == 0:
            sp_S[0] = S
            sp_q[0] = q
            sp_X[0] = X

        for i in range(n_steps):
            t = time_grid[i]
            tau = T - t

            # 1. Compute quotes
            r = S - q * gamma * SIGMA ** 2 * tau
            if strategy == 'inventory':
                ask = r + eta
                bid = r - eta
            else:  # symmetric
                ask = S + eta
                bid = S - eta

            if n == 0:
                sp_r[i] = r
                sp_bid[i] = bid
                sp_ask[i] = ask

            # 2. Compute distances (negative allowed — no clipping)
            delta_a = ask - S
            delta_b = S - bid

            # 3. Compute intensities
            lambda_a = A * np.exp(-K * delta_a)
            lambda_b = A * np.exp(-K * delta_b)

            # 4. Fill probabilities — exact Poisson
            p_a = 1.0 - np.exp(-lambda_a * DT)
            p_b = 1.0 - np.exp(-lambda_b * DT)

            # 5. Simulate fills (independent draws)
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

        terminal_profits[n] = X + q * S
        final_inventories[n] = q

    # Terminal quotes for sample path (tau=0 → r=S)
    r_T = sp_S[n_steps]
    sp_r[n_steps] = r_T
    if strategy == 'inventory':
        sp_ask[n_steps] = r_T + eta
        sp_bid[n_steps] = r_T - eta
    else:
        sp_ask[n_steps] = sp_S[n_steps] + eta
        sp_bid[n_steps] = sp_S[n_steps] - eta

    sample_path = {
        't':   time_grid,
        'S':   sp_S,
        'r':   sp_r,
        'bid': sp_bid,
        'ask': sp_ask,
        'q':   sp_q,
        'X':   sp_X,
    }

    return {
        'terminal_profits':  terminal_profits,
        'final_inventories': final_inventories,
        'sample_path':       sample_path,
        'psi':               psi,
        'eta':               eta,
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_exp1():
    """Run Experiment 1 across all gamma values and both strategies.

    Prints and saves a summary table; produces sample-path and histogram plots.

    Returns
    -------
    pd.DataFrame
        Summary statistics table.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    all_results = {}

    for gamma in GAMMAS:
        for strategy in ('inventory', 'symmetric'):
            res = simulate_exp1_paths(gamma, strategy, seed=42, N=N)
            profits = res['terminal_profits']
            invs = res['final_inventories']

            rows.append({
                'gamma':       gamma,
                'strategy':    strategy,
                'mean_profit': np.mean(profits),
                'std_profit':  np.std(profits),
                'mean_inv':    np.mean(invs),
                'std_inv':     np.std(invs),
            })
            all_results[(gamma, strategy)] = res

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(RESULTS_DIR / 'exp1_summary_table.csv', index=False)

    for gamma in GAMMAS:
        _plot_sample_path(gamma, all_results)
        _plot_profit_histogram(gamma, all_results)

    return df


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_sample_path(gamma, all_results):
    sp = all_results[(gamma, 'inventory')]['sample_path']

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(sp['t'], sp['S'],   color='black',  linestyle='-',  label='$S_t$')
    axes[0].plot(sp['t'], sp['r'],   color='blue',   linestyle='--', label='$r_t$')
    axes[0].plot(sp['t'], sp['bid'], color='red',    linestyle='-',  label='bid')
    axes[0].plot(sp['t'], sp['ask'], color='green',  linestyle='-',  label='ask')
    axes[0].set_ylabel('Price')
    axes[0].set_title(f'Sample Path — inventory strategy  (γ={gamma})')
    axes[0].legend(loc='upper left')

    axes[1].plot(sp['t'], sp['q'], color='purple', label='$q_t$')
    axes[1].set_ylabel('Inventory')
    axes[1].set_xlabel('Time')
    axes[1].legend(loc='upper left')

    plt.tight_layout()
    fname = RESULTS_DIR / f'exp1_path_gamma_{gamma}.png'
    plt.savefig(fname, dpi=100)
    plt.close(fig)


def _plot_profit_histogram(gamma, all_results):
    profits_inv = all_results[(gamma, 'inventory')]['terminal_profits']
    profits_sym = all_results[(gamma, 'symmetric')]['terminal_profits']

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(profits_inv, bins=30, alpha=0.5, color='blue',   label='inventory')
    ax.hist(profits_sym, bins=30, alpha=0.5, color='orange', label='symmetric')
    ax.axvline(np.mean(profits_inv), color='blue',   linestyle='--', linewidth=2,
               label=f'inv mean={np.mean(profits_inv):.2f}')
    ax.axvline(np.mean(profits_sym), color='orange', linestyle='--', linewidth=2,
               label=f'sym mean={np.mean(profits_sym):.2f}')
    ax.set_xlabel('Terminal Profit')
    ax.set_ylabel('Count')
    ax.set_title(f'Terminal Profit Distribution  (γ={gamma})')
    ax.legend()

    plt.tight_layout()
    fname = RESULTS_DIR / f'exp1_hist_gamma_{gamma}.png'
    plt.savefig(fname, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    df = run_exp1()
    print('\nSummary table:')
    print(df.to_string(index=False))
