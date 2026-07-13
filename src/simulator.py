"""Monte Carlo simulator for the Avellaneda-Stoikov (2008) market-making model."""

import numpy as np
from typing import Any, Dict, Tuple

from src.params import ModelParams


def compute_spread(
    params: ModelParams,
    gamma: float,
    spread_mode: str,
) -> Tuple[float, np.ndarray]:
    """
    Compute the total bid-ask spread (psi) for each time step.

    Parameters
    ----------
    params : ModelParams
        Validated model parameters.
    gamma : float
        Risk-aversion coefficient.
    spread_mode : str
        'table_faithful'  — constant spread derived from the closed-form table
                           in A&S (2008); ignores time-varying component.
        'equation_faithful' — full time-varying spread from the A&S equation,
                              which decays to its floor as t → T.

    Returns
    -------
    psi_scalar : float
        For 'table_faithful': the constant spread value.
        For 'equation_faithful': the mean spread across all steps.
    psi_array : np.ndarray, shape (n_steps,)
        Per-step spread values.  Constant for 'table_faithful';
        time-varying for 'equation_faithful'.
    """
    n_steps = params.n_steps
    log_term = (2.0 / gamma) * np.log(1.0 + gamma / params.k)

    if spread_mode == "table_faithful":
        psi_scalar = log_term
        psi_array = np.full(n_steps, psi_scalar)
    else:  # equation_faithful
        # Evaluate psi at the START of each step: t = time_grid[0..n_steps-1]
        t_steps = params.time_grid[:n_steps]
        time_to_maturity = params.T - t_steps
        psi_array = gamma * params.sigma ** 2 * time_to_maturity + log_term
        psi_scalar = float(psi_array.mean())

    return psi_scalar, psi_array


def simulate_paths(
    params: ModelParams,
    gamma: float,
    strategy: str,
    spread_mode: str,
    fill_mode: str,
    simultaneous_fills: bool,
    clip_delta: bool,
    seed: int = 42,
    store_one_path: bool = True,
) -> Dict[str, Any]:
    """
    Simulate N_paths Monte Carlo paths of the Avellaneda-Stoikov market-making model.

    Parameters
    ----------
    params : ModelParams
        Validated model parameters.
    gamma : float
        Risk-aversion coefficient (controls spread width and inventory penalty).
    strategy : str
        'inventory'  — quotes centred on the reservation price r_t.
        'symmetric'  — quotes centred on the current mid-price S_t.
    spread_mode : str
        'table_faithful'   — constant half-spread eta = (1/gamma)*ln(1+gamma/k).
        'equation_faithful'— time-varying half-spread from the full A&S formula.
    fill_mode : str
        'exact_poisson' — fill probability p = 1 - exp(-lambda * dt).
        'bernoulli'     — linear approximation p = min(lambda * dt, 1).
    simultaneous_fills : bool
        True  — ask and bid fills are drawn independently.
        False — fills are mutually exclusive (3-outcome draw on a single uniform).
    clip_delta : bool
        True  — negative quote distances are clipped to zero before computing
                intensities (prevents intensity blow-up).
        False — negative distances are passed through as-is.
    seed : int, optional
        Random seed for reproducibility (default 42).
    store_one_path : bool, optional
        If True, the first simulated path is stored in full detail (default True).

    Returns
    -------
    dict with keys
        'terminal_profits'   : np.ndarray, shape (N,) — X_T + q_T * S_T per path.
        'final_inventories'  : np.ndarray, shape (N,) — q_T per path.
        'sample_path'        : dict with 'S','r','bid','ask','q','X','t',
                               each of shape (n_steps+1,); None if store_one_path=False.
        'gamma'              : float
        'strategy'           : str
        'spread_mode'        : str
        'fill_mode'          : str
        'simultaneous_fills' : bool
        'clip_delta'         : bool
        'psi'                : float (table_faithful) or np.ndarray (equation_faithful)
        'n_lambda_dt_gt_1'   : int — path×step count where any lambda*dt > 1.
        'n_negative_delta'   : int — path×step count where any delta < 0 (pre-clip).
    """
    params.validate()

    rng = np.random.default_rng(seed)
    n_steps = params.n_steps
    N = params.N_paths
    time_grid = params.time_grid
    sigma_sqrt_dt = params.sigma * np.sqrt(params.dt)

    # ------------------------------------------------------------------
    # Spread / half-spread setup
    # ------------------------------------------------------------------
    psi_scalar, psi_array = compute_spread(params, gamma, spread_mode)

    if spread_mode == "table_faithful":
        eta_const = psi_scalar / 2.0          # scalar
        eta_steps = None
    else:
        eta_steps = psi_array / 2.0            # shape (n_steps,)

    # ------------------------------------------------------------------
    # Pre-generate all random numbers (ensures reproducibility regardless
    # of which fill / simultaneous mode is chosen)
    # ------------------------------------------------------------------
    price_signs = rng.choice([-1.0, 1.0], size=(N, n_steps))
    ask_uniforms = rng.random((N, n_steps))
    bid_uniforms = rng.random((N, n_steps))

    # ------------------------------------------------------------------
    # Output arrays
    # ------------------------------------------------------------------
    terminal_profits = np.empty(N)
    final_inventories = np.empty(N)
    sample_path: Dict[str, Any] | None = None

    n_lambda_dt_gt_1 = 0
    n_negative_delta = 0

    # ------------------------------------------------------------------
    # Main simulation loop
    # ------------------------------------------------------------------
    for i in range(N):
        S = params.S0
        q = float(params.q0)
        X = params.X0

        if i == 0 and store_one_path:
            path_t: list = []
            path_S: list = []
            path_r: list = []
            path_bid: list = []
            path_ask: list = []
            path_q: list = []
            path_X: list = []

        for n in range(n_steps):
            t = time_grid[n]
            time_to_maturity = params.T - t

            # ---- Reservation price ----
            r = S - q * gamma * params.sigma ** 2 * time_to_maturity

            # ---- Half-spread ----
            eta_n = eta_const if spread_mode == "table_faithful" else eta_steps[n]

            # ---- Quotes ----
            if strategy == "inventory":
                ask_price = r + eta_n
                bid_price = r - eta_n
            else:  # symmetric
                ask_price = S + eta_n
                bid_price = S - eta_n

            # ---- Distances from mid-price ----
            delta_a = ask_price - S   # positive ⇒ ask above mid
            delta_b = S - bid_price   # positive ⇒ bid below mid

            if delta_a < 0.0 or delta_b < 0.0:
                n_negative_delta += 1

            if clip_delta:
                delta_a = max(delta_a, 0.0)
                delta_b = max(delta_b, 0.0)

            # ---- Arrival intensities ----
            lambda_a = params.A * np.exp(-params.k * delta_a)
            lambda_b = params.A * np.exp(-params.k * delta_b)

            if lambda_a * params.dt > 1.0 or lambda_b * params.dt > 1.0:
                n_lambda_dt_gt_1 += 1

            # ---- Fill probabilities ----
            if fill_mode == "exact_poisson":
                p_a = 1.0 - np.exp(-lambda_a * params.dt)
                p_b = 1.0 - np.exp(-lambda_b * params.dt)
            else:  # bernoulli
                p_a = min(lambda_a * params.dt, 1.0)
                p_b = min(lambda_b * params.dt, 1.0)

            # ---- Store sample path state BEFORE fills and price move ----
            if i == 0 and store_one_path:
                path_t.append(t)
                path_S.append(S)
                path_r.append(r)
                path_bid.append(bid_price)
                path_ask.append(ask_price)
                path_q.append(q)
                path_X.append(X)

            # ---- Fill simulation ----
            if simultaneous_fills:
                ask_fill = ask_uniforms[i, n] < p_a
                bid_fill = bid_uniforms[i, n] < p_b
            else:
                # 3-outcome mutually exclusive draw on a single uniform
                outcome = ask_uniforms[i, n]
                ask_fill = outcome < p_a
                bid_fill = (not ask_fill) and (outcome < p_a + p_b * (1.0 - p_a))

            # ---- Apply fills ----
            if ask_fill:
                q -= 1.0
                X += ask_price
            if bid_fill:
                q += 1.0
                X -= bid_price

            # ---- Mid-price evolution ----
            S += price_signs[i, n] * sigma_sqrt_dt

        # ------------------------------------------------------------------
        # Terminal state (append to sample path)
        # ------------------------------------------------------------------
        if i == 0 and store_one_path:
            t_T = time_grid[n_steps]  # = params.T
            # At T, time_to_maturity = 0 ⇒ r_T = S
            r_T = S - q * gamma * params.sigma ** 2 * 0.0

            # Half-spread at T (time_to_maturity = 0):
            # equation_faithful collapses to the same floor term as table_faithful
            log_term_T = (2.0 / gamma) * np.log(1.0 + gamma / params.k)
            eta_T = log_term_T / 2.0

            if strategy == "inventory":
                ask_T = r_T + eta_T
                bid_T = r_T - eta_T
            else:
                ask_T = S + eta_T
                bid_T = S - eta_T

            path_t.append(t_T)
            path_S.append(S)
            path_r.append(r_T)
            path_bid.append(bid_T)
            path_ask.append(ask_T)
            path_q.append(q)
            path_X.append(X)

            sample_path = {
                "t":   np.array(path_t),
                "S":   np.array(path_S),
                "r":   np.array(path_r),
                "bid": np.array(path_bid),
                "ask": np.array(path_ask),
                "q":   np.array(path_q),
                "X":   np.array(path_X),
            }

        terminal_profits[i] = X + q * S
        final_inventories[i] = q

    return {
        "terminal_profits":   terminal_profits,
        "final_inventories":  final_inventories,
        "sample_path":        sample_path,
        "gamma":              gamma,
        "strategy":           strategy,
        "spread_mode":        spread_mode,
        "fill_mode":          fill_mode,
        "simultaneous_fills": simultaneous_fills,
        "clip_delta":         clip_delta,
        "psi":                psi_scalar if spread_mode == "table_faithful" else psi_array,
        "n_lambda_dt_gt_1":   n_lambda_dt_gt_1,
        "n_negative_delta":   n_negative_delta,
    }
