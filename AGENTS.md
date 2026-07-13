# Project: Avellaneda-Stoikov Monte Carlo Replication

## Repository layout
```
exp/          # self-contained experiment scripts (exp_1.py, exp_2.py, …)
tests/        # pytest test suite (test_exp_1.py, test_exp_2.py, …)
src/          # shared library (simulator, strategies, metrics, plots, params)
results/      # generated PNGs and CSVs (gitkeep; .gitignore excludes large files)
data/         # raw/cached market data
```

## Model parameters (shared across all experiments)
- S0=100, T=1, SIGMA=2, DT=0.005 → n_steps=200
- Q0=0, X0=0, A=140, K=1.5, N_PATHS=1000
- GAMMAS = [0.01, 0.1, 0.5]
- RESULTS_DIR = project_root/results (computed via `Path(__file__).parent.parent / "results"`)

## Spread formulas
| Experiment | Formula | Key property |
|---|---|---|
| Exp 1 (table-faithful) | `psi = (2/gamma)*ln(1+gamma/k)` | Constant throughout [0,T] |
| Exp 2 (equation-faithful) | `psi_t = gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)` | Decreases to psi_table at t=T |

psi_at_t0 − psi_at_T = gamma * sigma² * T  (exactly)

## Simulation conventions (both exp_1 and exp_2)
- Outer loop: paths (n = 0..N-1); inner loop: time steps (i = 0..n_steps-1)
- Sample path recorded for path index n==0 only
- Pre-generate ALL random numbers before path loop (shape: (N, n_steps))
- exp_1: uses `rng.choice([-1, 1])` for price shocks (Bernoulli random walk)
- exp_2: uses `rng.standard_normal()` for price shocks (Brownian motion)
- Fill mode: exact Poisson  `p = 1 - exp(-lambda * dt)`
- Negative delta allowed (no clipping)
- Independent fills: ask and bid draws are separate
- Terminal wealth: X_T + q_T * S_T

## Quote rules
- **inventory**: r_t = S_t - q_t*gamma*sigma^2*(T-t); ask=r_t+eta_t, bid=r_t-eta_t
- **symmetric**: ask=S_t+eta_t, bid=S_t-eta_t

## Alternative distance formula (inventory, exp_2 internal check)
- delta_a = ((1-2*q)*gamma*sigma^2*(T-t))/2 + (1/gamma)*ln(1+gamma/k) ≡ ask - S
- delta_b = ((1+2*q)*gamma*sigma^2*(T-t))/2 + (1/gamma)*ln(1+gamma/k) ≡ S - bid
- This identity is asserted on path 0 at every step inside `simulate_exp2_paths`

## sample_path dict keys
- exp_1: 't', 'S', 'r', 'bid', 'ask', 'q', 'X'  — each shape (n_steps+1,)
- exp_2: 't', 'S', 'r', 'bid', 'ask', 'q', 'X', 'eta'  — each shape (n_steps+1,)

## Result dict keys
- exp_1: terminal_profits, final_inventories, sample_path, psi, eta
- exp_2: terminal_profits, final_inventories, sample_path, psi_at_t0, psi_at_T

## Experiment 3 — Implementation Sensitivity Study (exp_3.py)
Fixes table-faithful constant spread and varies 3 implementation knobs:
- **fill_mode**: `'exact_poisson'` p=1-exp(-λΔt) vs `'bernoulli'` p=min(λΔt,1)
- **simultaneous_fills**: `True` (independent draws) vs `False` (mutually exclusive via single uniform)
- **clip_delta**: `False` (allow negative deltas) vs `True` (clip to 0 before computing λ)

All 8 combinations × 3 gammas × 2 strategies = 48 runs.

Key implementation details (exp_3.py):
- Uses **lowercase** module-level constants: `sigma`, `dt`, `k` (unlike exp_1/exp_2 which use UPPERCASE)
- Vectorised simulation: all N paths processed simultaneously per time-step
- Pre-generates Z (N,n_steps), U1 (N,n_steps), U2 (N,n_steps) before the step loop
- Exponent clipped at 500 to prevent float64 overflow: `A * np.exp(np.minimum(-k*delta, 500.0))`
- `simulate_one_variant(gamma, strategy, fill_mode, simultaneous_fills, clip_delta, seed=42, N=1000)` → dict
- `run_exp3(gammas=None, N=1000, variants=None)` accepts optional overrides for testing
- `recommend_default_implementation(df)` → dict with recommended settings
- Recommendation: `exact_poisson + clip_delta=True` → zero λΔt>1, ranking preserved

Non-simultaneous fill partition of [0,1]:
  - `[0, p_a)` → ask fills
  - `[p_a, p_a + p_b*(1-p_a))` → bid fills
  - `[p_a + p_b*(1-p_a), 1]` → no fill

**float64 saturation note** (test_3): `1 - exp(-x) == 1.0` when x ≥ 38; test cases
must keep λ·Δt < 38 to verify strict inequality p_exact < 1.

## Test infrastructure
- pytest discovers tests via `tests/test_exp_*.py`
- `exp/` has `__init__.py`, so tests import as `from exp.exp_X import ...`
- `tests/conftest.py` provides `model_params` and `gammas` fixtures (added for exp_3)

## Running tests
```bash
cd /workspace/project
python -m pytest tests/ -v                # all 30 tests
python -m pytest tests/test_exp_3.py -v  # exp3 only (10 tests)
python exp/exp_3.py                       # run full experiment + generate results
```

## matplotlib
Always add `import matplotlib; matplotlib.use('Agg')` before `import matplotlib.pyplot as plt`
to avoid display errors in headless environments.

## Known results (N=1000, seed=42)
Exp 2 summary (time-varying spread):
| gamma | strategy  | mean_profit | std_profit | psi_at_t0 | psi_at_T |
|-------|-----------|-------------|------------|-----------|----------|
| 0.01  | inventory | 60.16       | 9.02       | 1.3689    | 1.3289   |
| 0.01  | symmetric | 60.31       | 12.76      | 1.3689    | 1.3289   |
| 0.10  | inventory | 57.04       | 6.34       | 1.6908    | 1.2908   |
| 0.10  | symmetric | 60.72       | 12.33      | 1.6908    | 1.2908   |
| 0.50  | inventory | 42.74       | 5.35       | 3.1507    | 1.1507   |
| 0.50  | symmetric | 53.85       | 10.79      | 3.1507    | 1.1507   |
