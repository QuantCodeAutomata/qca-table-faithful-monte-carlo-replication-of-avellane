"""Plotting utilities for the Avellaneda-Stoikov Monte Carlo replication."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_sample_path(
    sample_path: dict,
    gamma: float,
    strategy: str,
    save_path: str = None,
) -> None:
    """
    Plot one illustrative simulation path showing prices and inventory.

    Parameters
    ----------
    sample_path : dict
        Dictionary with keys 'S', 'r', 'bid', 'ask', 'q', 'X', 't',
        each a 1-D array of length n_steps + 1.
    gamma : float
        Risk-aversion coefficient (used for the plot title).
    strategy : str
        Strategy name (used for the plot title).
    save_path : str, optional
        File path to save the figure.  If None the figure is shown
        interactively instead.
    """
    t = sample_path["t"]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # --- Subplot 1: price tracks ---
    ax1 = axes[0]
    ax1.plot(t, sample_path["S"],   label="Mid price $S_t$",          lw=1.5)
    ax1.plot(t, sample_path["r"],   label="Reservation price $r_t$",  lw=1.2, ls="--")
    ax1.plot(t, sample_path["ask"], label="Ask quote",                 lw=1.0, ls=":")
    ax1.plot(t, sample_path["bid"], label="Bid quote",                 lw=1.0, ls=":")
    ax1.set_ylabel("Price")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, alpha=0.3)

    # --- Subplot 2: inventory ---
    ax2 = axes[1]
    ax2.step(t, sample_path["q"], where="post", label="Inventory $q_t$", lw=1.5, color="tab:orange")
    ax2.axhline(0, color="k", lw=0.8, ls="--")
    ax2.set_xlabel("Time $t$")
    ax2.set_ylabel("Inventory")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f"Sample Path: gamma={gamma}, strategy={strategy}", fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_profit_histogram(
    inv_profits: np.ndarray,
    sym_profits: np.ndarray,
    gamma: float,
    spread_mode: str,
    save_path: str = None,
) -> None:
    """
    Plot overlapping histograms of terminal profits for the two strategies.

    Parameters
    ----------
    inv_profits : np.ndarray, shape (N,)
        Terminal profits from the inventory strategy.
    sym_profits : np.ndarray, shape (N,)
        Terminal profits from the symmetric strategy.
    gamma : float
        Risk-aversion coefficient (used for the plot title).
    spread_mode : str
        Spread mode label (used for the plot title).
    save_path : str, optional
        File path to save the figure.  If None the figure is shown
        interactively.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        inv_profits,
        bins=30,
        alpha=0.5,
        label="Inventory strategy",
        density=True,
    )
    ax.hist(
        sym_profits,
        bins=30,
        alpha=0.5,
        label="Symmetric strategy",
        density=True,
    )

    ax.set_xlabel("Terminal profit $X_T + q_T S_T$")
    ax.set_ylabel("Density")
    ax.set_title(
        f"Terminal Profit Distribution\ngamma={gamma}, spread_mode={spread_mode}"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_sensitivity_heatmap(
    df,
    metric: str,
    save_path: str = None,
) -> None:
    """
    Visualise sensitivity analysis results as a grouped bar chart.

    Designed for Experiment 3 output where model variants (``fill_mode``,
    ``clip_delta``) are compared across strategies and gamma values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns including ``gamma``, ``strategy``,
        ``fill_mode``, ``clip_delta``, and the chosen *metric*.
    metric : str
        Column name to visualise, e.g. ``'mean_profit'``, ``'std_profit'``,
        or ``'std_inv'``.
    save_path : str, optional
        File path to save the figure.  If None the figure is shown
        interactively.
    """
    # Build a pivot-friendly label for each variant
    df = df.copy()
    df["variant"] = (
        df["fill_mode"].astype(str)
        + "\nclip="
        + df["clip_delta"].astype(str)
    )

    gammas = sorted(df["gamma"].unique())
    strategies = sorted(df["strategy"].unique())
    variants = df["variant"].unique().tolist()

    n_gammas = len(gammas)
    fig, axes = plt.subplots(
        1,
        n_gammas,
        figsize=(6 * n_gammas, 5),
        sharey=True,
    )
    if n_gammas == 1:
        axes = [axes]

    for ax, g in zip(axes, gammas):
        pivot = (
            df[df["gamma"] == g]
            .pivot_table(index="variant", columns="strategy", values=metric)
        )
        pivot = pivot.reindex(index=[v for v in variants if v in pivot.index])

        x = np.arange(len(pivot))
        width = 0.35
        for j, strat in enumerate(strategies):
            if strat in pivot.columns:
                ax.bar(
                    x + j * width,
                    pivot[strat].values,
                    width=width,
                    label=strat,
                    alpha=0.8,
                )
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(pivot.index, fontsize=7)
        ax.set_title(f"gamma={g}")
        ax.set_xlabel("Variant")
        if ax is axes[0]:
            ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(fontsize=8)

    fig.suptitle(f"Sensitivity Analysis — {metric}", fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
