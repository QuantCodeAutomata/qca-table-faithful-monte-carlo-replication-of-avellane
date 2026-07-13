# Avellaneda-Stoikov Market-Making Monte Carlo Replication

A Monte Carlo replication study of the optimal market-making model introduced by
Avellaneda and Stoikov (2008).  The project systematically explores how modelling
choices — strategy type, spread formula, fill-probability approximation, and
simultaneous-fill assumptions — affect simulated terminal profits and inventory
risk.

---

## Overview of Experiments

### Experiment 1 — Inventory vs. Symmetric Strategy

Compares the **inventory-aware** strategy (quotes centred on the reservation
price `r_t = S_t − q_t γ σ² (T − t)`) against the **symmetric** strategy
(quotes centred on the mid-price `S_t`) for multiple risk-aversion levels `γ`.

Both spread modes (`table_faithful`, `equation_faithful`) and default fill
settings are tested.  Output includes per-strategy profit distributions and a
summary results table.

### Experiment 2 — Spread Mode Sensitivity

Isolates the effect of the spread formula:

| Mode | Half-spread `η` |
|---|---|
| `table_faithful` | `(1/γ) ln(1 + γ/k)` — constant throughout the day |
| `equation_faithful` | `[γ σ² (T−t) + (2/γ) ln(1+γ/k)] / 2` — widens early, narrows at close |

Plots sample price paths and histograms for each mode; tabulates mean profit
and profit standard deviation.

### Experiment 3 — Fill-Model & Clipping Sensitivity

Sweeps four modelling knobs simultaneously:

| Knob | Values |
|---|---|
| `fill_mode` | `exact_poisson`, `bernoulli` |
| `simultaneous_fills` | `True` (independent), `False` (mutually exclusive) |
| `clip_delta` | `True`, `False` |
| `strategy` | `inventory`, `symmetric` |

Produces a sensitivity heatmap comparing mean profit, profit standard deviation,
and inventory standard deviation across all variant combinations.

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd avellaneda-stoikov-mc

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Dependencies require Python ≥ 3.11.

---

## Usage

Each experiment lives in the `exp/` directory as a self-contained script.

```bash
# Experiment 1 — Inventory vs. Symmetric
python exp/exp1_inventory_vs_symmetric.py

# Experiment 2 — Spread mode sensitivity
python exp/exp2_spread_mode.py

# Experiment 3 — Fill-model & clipping sensitivity
python exp/exp3_sensitivity.py
```

All scripts write figures (`.png`) and tabular results (`.csv`) to the
`results/` directory.  A narrative summary is appended to
`results/RESULTS.md` after each run.

### Running the test suite

```bash
pytest tests/ -v
```

---

## Repository Layout

```
.
├── data/               # Raw or cached market data (kept in git via .gitkeep)
├── exp/                # Experiment entry-point scripts
│   ├── exp1_inventory_vs_symmetric.py
│   ├── exp2_spread_mode.py
│   └── exp3_sensitivity.py
├── results/            # Generated figures, CSVs, and RESULTS.md
├── src/                # Shared simulation library
│   ├── __init__.py
│   ├── params.py       # ModelParams dataclass
│   ├── simulator.py    # Core Monte Carlo engine
│   ├── strategies.py   # InventoryStrategy / SymmetricStrategy classes
│   ├── metrics.py      # Summary statistics and DataFrame builder
│   └── plots.py        # Plotting helpers
├── tests/              # pytest test suite
├── requirements.txt
└── README.md
```

---

## Citation

> Avellaneda, M. and Stoikov, S. (2008).  
> **High-frequency trading in a limit order book.**  
> *Quantitative Finance*, 8(3), 217–224.  
> https://doi.org/10.1080/14697680701381228
