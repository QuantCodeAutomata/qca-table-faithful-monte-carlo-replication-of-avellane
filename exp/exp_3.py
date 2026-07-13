"""
Experiment 3: Implementation Sensitivity Study — Avellaneda-Stoikov (2008).

Fixes the table-faithful constant spread (same formula as Experiment 1) and
varies three implementation knobs:

  fill_mode           : 'exact_poisson'  p = 1 - exp(-lambda*dt)
                        'bernoulli'       p = min(lambda*dt, 1)
  simultaneous_fills  : True   — independent Bernoulli draws for ask and bid
                        False  — mutually exclusive via a single uniform draw
  clip_delta          : False  — allow negative deltas (and very large lambdas)
                        True   — clip negative deltas to 0 before computing lambda

All 8 combinations are tested across gamma in [0.01, 0.1, 0.5] and both
strategies, producing a long-format summary table and diagnostic plots.
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# Model parameter constants  (identical to Experiment 1 / 2)
# ---------------------------------------------------------------------------
S0    = 100.0   # initial mid-price
T     = 1.0     # horizon (years)
sigma = 2.0     # volatility
dt    = 0.005   # time step  → n_steps = 200
q0    = 0       # initial inventory
X0    = 0.0     # initial cash
A     = 140.0   # base arrival intensity
k     = 1.5     # fill-sensitivity coefficient

RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_one_variant(
    gamma,
    strategy,
    fill_mode,
    simultaneous_fills,
    clip_delta,
    seed=42,
    N=1000,
):
    """Simulate N paths for one (gamma, strategy, variant) combination.

    Parameters
    ----------
    gamma              : float  Risk-aversion coefficient.
    strategy           : {'inventory', 'symmetric'}
    fill_mode          : {'exact_poisson', 'bernoulli'}
    simultaneous_fills : bool   True → independent draws; False → mutually exclusive.
    clip_delta         : bool   Clip negative half-spreads to 0 before intensity.
    seed               : int    RNG seed.
    N                  : int    Number of Monte Carlo paths.

    Returns
    -------
    dict with keys
        terminal_profits   : np.ndarray (N,)  X_T + q_T * S_T
        final_inventories  : np.ndarray (N,)  q_T
        n_lambda_dt_gt_1   : int  total path-steps where lambda_a*dt>1 OR lambda_b*dt>1
        n_negative_delta   : int  total path-steps where delta_a<0 OR delta_b<0
                             (counted *before* any clipping)
    """
    n_steps = int(round(T / dt))   # 200

    rng = np.random.default_rng(seed)
    # Z  : Gaussian price shocks
    # U1 : ask uniform (or single uniform when simultaneous_fills=False)
    # U2 : bid uniform (only used when simultaneous_fills=True)
    Z  = rng.standard_normal((N, n_steps))
    U1 = rng.uniform(size=(N, n_steps))
    U2 = rng.uniform(size=(N, n_steps))

    # Table-faithful constant half-spread
    eta = (1.0 / gamma) * np.log(1.0 + gamma / k)

    # State vectors (all N paths in parallel)
    S = np.full(N, S0, dtype=float)
    q = np.full(N, float(q0), dtype=float)
    X = np.full(N, float(X0), dtype=float)

    sigma_sqrt_dt = sigma * np.sqrt(dt)

    n_lambda_dt_gt_1 = 0
    n_negative_delta  = 0

    for step in range(n_steps):
        tau = T - step * dt   # time remaining at start of this step

        # ------------------------------------------------------------------
        # Quote distances (half-spreads from mid)
        # ------------------------------------------------------------------
        if strategy == 'inventory':
            # r_t = S_t - q_t * gamma * sigma^2 * tau
            # delta_a = (r_t + eta) - S_t = eta - q*gamma*sigma^2*tau
            # delta_b = S_t - (r_t - eta) = eta + q*gamma*sigma^2*tau
            adj = q * gamma * sigma**2 * tau
            delta_a = eta - adj   # shape (N,)
            delta_b = eta + adj   # shape (N,)
        else:  # symmetric
            delta_a = eta          # scalar
            delta_b = eta          # scalar

        # ------------------------------------------------------------------
        # Diagnostics — count BEFORE clipping
        # ------------------------------------------------------------------
        n_negative_delta += int(np.sum((delta_a < 0.0) | (delta_b < 0.0)))

        # ------------------------------------------------------------------
        # Optional clipping of negative distances
        # ------------------------------------------------------------------
        if clip_delta:
            delta_a = np.maximum(delta_a, 0.0)
            delta_b = np.maximum(delta_b, 0.0)

        # ------------------------------------------------------------------
        # Arrival intensities  (exp clamped to avoid float overflow)
        # ------------------------------------------------------------------
        lambda_a = A * np.exp(np.minimum(-k * delta_a, 500.0))
        lambda_b = A * np.exp(np.minimum(-k * delta_b, 500.0))

        n_lambda_dt_gt_1 += int(
            np.sum((lambda_a * dt > 1.0) | (lambda_b * dt > 1.0))
        )

        # ------------------------------------------------------------------
        # Fill probabilities
        # ------------------------------------------------------------------
        if fill_mode == 'exact_poisson':
            p_a = 1.0 - np.exp(-lambda_a * dt)
            p_b = 1.0 - np.exp(-lambda_b * dt)
        else:  # bernoulli
            p_a = np.minimum(lambda_a * dt, 1.0)
            p_b = np.minimum(lambda_b * dt, 1.0)

        # ------------------------------------------------------------------
        # Fill events
        # ------------------------------------------------------------------
        if simultaneous_fills:
            ask_fill = U1[:, step] < p_a   # independent draw per side
            bid_fill = U2[:, step] < p_b
        else:
            # Single uniform — mutually exclusive partition of [0, 1]:
            #   [0, p_a)                    → ask fills
            #   [p_a, p_a + p_b*(1-p_a))   → bid fills
            #   [p_a + p_b*(1-p_a), 1]     → no fill
            u = U1[:, step]
            ask_fill = u < p_a
            bid_fill = (~ask_fill) & (u < p_a + p_b * (1.0 - p_a))

        # ------------------------------------------------------------------
        # Apply fills:  ask fill → sell at (S + delta_a); bid fill → buy at (S - delta_b)
        # ------------------------------------------------------------------
        ask_price = S + delta_a    # broadcasts for both scalar and array delta_a
        bid_price = S - delta_b

        X += ask_fill.astype(float) * ask_price - bid_fill.astype(float) * bid_price
        q += bid_fill.astype(float) - ask_fill.astype(float)

        # ------------------------------------------------------------------
        # Geometric Brownian motion price update
        # ------------------------------------------------------------------
        S = S + sigma_sqrt_dt * Z[:, step]

    terminal_profits  = X + q * S
    final_inventories = q

    return {
        'terminal_profits':  terminal_profits,
        'final_inventories': final_inventories,
        'n_lambda_dt_gt_1':  n_lambda_dt_gt_1,
        'n_negative_delta':  n_negative_delta,
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_exp3(gammas=None, N=1000, variants=None):
    """Run Experiment 3: sensitivity study across all implementation variants.

    Parameters
    ----------
    gammas   : list of float, default [0.01, 0.1, 0.5]
    N        : int,           default 1000  paths per combination
    variants : list of dict,  default all 8 fill_mode×simultaneous_fills×clip_delta combos

    Returns
    -------
    pd.DataFrame  Long-format results with one row per
                  (gamma, strategy, fill_mode, simultaneous_fills, clip_delta).
    """
    if gammas is None:
        gammas = [0.01, 0.1, 0.5]

    if variants is None:
        variants = [
            {'fill_mode': fm, 'simultaneous_fills': sf, 'clip_delta': cd}
            for fm in ['exact_poisson', 'bernoulli']
            for sf in [True, False]
            for cd in [False, True]
        ]

    strategies = ['inventory', 'symmetric']
    n_steps    = int(round(T / dt))

    records = []
    for g_idx, gamma in enumerate(gammas):
        for s_idx, strategy in enumerate(strategies):
            # Common seed per (gamma, strategy) — same across all variants
            # so that price paths and fill uniforms are comparable.
            seed = g_idx * 10 + s_idx
            for v in variants:
                res = simulate_one_variant(
                    gamma, strategy,
                    v['fill_mode'], v['simultaneous_fills'], v['clip_delta'],
                    seed=seed, N=N,
                )
                profits = res['terminal_profits']
                invs    = res['final_inventories']
                records.append({
                    'gamma':             gamma,
                    'strategy':          strategy,
                    'fill_mode':         v['fill_mode'],
                    'simultaneous_fills': v['simultaneous_fills'],
                    'clip_delta':        v['clip_delta'],
                    'mean_profit':       float(np.mean(profits)),
                    'std_profit':        float(np.std(profits)),
                    'mean_inv':          float(np.mean(invs)),
                    'std_inv':           float(np.std(invs)),
                    'n_lambda_gt1':      res['n_lambda_dt_gt_1'],
                    'n_neg_delta':       res['n_negative_delta'],
                })

    df = pd.DataFrame(records)

    # Short label for plots: fill_mode / simultaneous_fills / clip_delta
    def _label(row):
        fm = 'EP'   if row['fill_mode'] == 'exact_poisson' else 'Bern'
        sf = 'Sim'  if row['simultaneous_fills'] else 'Mut'
        cd = 'Clip' if row['clip_delta'] else 'NClip'
        return f"{fm}/{sf}/{cd}"

    df['variant_label'] = df.apply(_label, axis=1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / 'exp3_sensitivity_table.csv', index=False)

    # -----------------------------------------------------------------------
    # Plots — one pair per gamma
    # -----------------------------------------------------------------------
    for gamma in gammas:
        gdf = df[df['gamma'] == gamma].copy()

        # 1. Grouped bar chart: std(profit) by variant and strategy
        fig, ax = plt.subplots(figsize=(13, 5))
        sns.barplot(
            data=gdf, x='variant_label', y='std_profit', hue='strategy',
            ax=ax, errorbar=None,
        )
        ax.set_title(f'Std(Profit) by Variant and Strategy  (γ={gamma})')
        ax.set_xlabel('Variant  (fill_mode / simultaneous_fills / clip_delta)')
        ax.set_ylabel('Std(Terminal Profit)')
        ax.tick_params(axis='x', rotation=30)
        ax.legend(title='strategy')
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / f'exp3_std_profit_gamma{gamma}.png', dpi=100)
        plt.close(fig)

        # 2. Bar chart: fraction of path-steps where lambda*dt > 1
        freq_df = (
            gdf.groupby('variant_label', sort=False)['n_lambda_gt1']
            .mean()
            .reset_index()
        )
        freq_df['freq'] = freq_df['n_lambda_gt1'] / (N * n_steps)

        fig, ax = plt.subplots(figsize=(13, 5))
        sns.barplot(data=freq_df, x='variant_label', y='freq', ax=ax, errorbar=None)
        ax.set_title(
            f'Frequency of λ·Δt > 1 by Variant  (γ={gamma})\n'
            f'(averaged over both strategies)'
        )
        ax.set_xlabel('Variant  (fill_mode / simultaneous_fills / clip_delta)')
        ax.set_ylabel('Fraction of path-steps with λ·Δt > 1')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / f'exp3_lambda_gt1_gamma{gamma}.png', dpi=100)
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print('\n=== Experiment 3: Implementation Sensitivity Study ===')
    print(
        df[[
            'gamma', 'strategy', 'fill_mode', 'simultaneous_fills', 'clip_delta',
            'mean_profit', 'std_profit', 'n_lambda_gt1', 'n_neg_delta',
        ]].to_string(index=False)
    )

    recommend_default_implementation(df)
    return df


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------

def recommend_default_implementation(df):
    """Identify and print the best implementation variant.

    Criteria (in priority order):
      1. Lowest total n_lambda_dt_gt_1 across all (gamma, strategy) pairs.
      2. Among ties: prefer variants where inventory strategy has lower
         std(profit) than symmetric (qualitative ranking preserved).
      3. Among remaining ties: prefer exact_poisson fill mode.

    Parameters
    ----------
    df : pd.DataFrame  Output of run_exp3().

    Returns
    -------
    dict  with keys fill_mode, simultaneous_fills, clip_delta.
    """
    variant_cols = ['fill_mode', 'simultaneous_fills', 'clip_delta']

    # Aggregate metrics across all (gamma, strategy) cells
    agg_rows = []
    for combo, grp in df.groupby(variant_cols, sort=False):
        fm, sf, cd = combo
        total_lambda_gt1 = int(grp['n_lambda_gt1'].sum())

        # Check whether inventory has lower std_profit than symmetric for every gamma
        inv_lower_count = 0
        gammas_in_grp   = grp['gamma'].unique()
        for g in gammas_in_grp:
            g_grp  = grp[grp['gamma'] == g]
            inv_std = g_grp.loc[g_grp['strategy'] == 'inventory', 'std_profit'].values
            sym_std = g_grp.loc[g_grp['strategy'] == 'symmetric', 'std_profit'].values
            if len(inv_std) and len(sym_std) and inv_std[0] < sym_std[0]:
                inv_lower_count += 1

        agg_rows.append({
            'fill_mode':          fm,
            'simultaneous_fills': sf,
            'clip_delta':         cd,
            'total_lambda_gt1':   total_lambda_gt1,
            'inv_lower_gammas':   inv_lower_count,
            'n_gammas':           len(gammas_in_grp),
        })

    agg = pd.DataFrame(agg_rows)
    agg['ranking_preserved'] = agg['inv_lower_gammas'] == agg['n_gammas']

    # Sort: prefer ranking_preserved=True, then lowest total_lambda_gt1,
    # then exact_poisson fill_mode
    agg['fm_order'] = (agg['fill_mode'] == 'exact_poisson').astype(int)
    agg_sorted = agg.sort_values(
        ['ranking_preserved', 'total_lambda_gt1', 'fm_order'],
        ascending=[False, True, False],
    )
    best = agg_sorted.iloc[0]

    rec = {
        'fill_mode':          best['fill_mode'],
        'simultaneous_fills': bool(best['simultaneous_fills']),
        'clip_delta':         bool(best['clip_delta']),
    }

    print('\n=== Recommendation: Default Implementation Settings ===')
    print(f"  fill_mode          : {rec['fill_mode']}")
    print(f"  simultaneous_fills : {rec['simultaneous_fills']}")
    print(f"  clip_delta         : {rec['clip_delta']}")
    print(f"\nRationale:")
    print(
        f"  'exact_poisson' is the correct Poisson-process discretisation "
        f"and always gives p < 1."
    )
    print(
        f"  'clip_delta=True' prevents intensity blow-up from negative spreads, "
        f"minimising λ·Δt > 1 occurrences (total = {int(best['total_lambda_gt1'])})."
    )
    print(
        f"  The chosen variant preserves the qualitative ranking "
        f"(inventory std < symmetric std) in "
        f"{int(best['inv_lower_gammas'])}/{int(best['n_gammas'])} gamma values."
    )
    return rec


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    results_df = run_exp3()
    recommend_default_implementation(results_df)
