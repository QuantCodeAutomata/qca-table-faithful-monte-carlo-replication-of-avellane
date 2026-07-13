"""
Strategy classes for the Avellaneda-Stoikov (2008) market-making model.

These classes serve as self-contained, readable references for the quoting
logic embedded in the simulator.  Each exposes a single ``quote`` method
that returns a :class:`QuoteResult` for a given market state.
"""

from dataclasses import dataclass
import numpy as np

from src.params import ModelParams
from typing import Tuple


@dataclass
class QuoteResult:
    """
    Structured output of a quoting strategy at one instant.

    Attributes
    ----------
    reservation_price : float
        The indifference (reservation) price r_t used to centre the spread.
    eta : float
        Half-spread applied symmetrically around the reservation or mid price.
    ask_price : float
        Posted ask quote.
    bid_price : float
        Posted bid quote.
    delta_a : float
        Ask distance from mid-price S_t (positive ⇒ ask is above mid).
    delta_b : float
        Bid distance from mid-price S_t (positive ⇒ bid is below mid).
    """

    reservation_price: float
    eta: float
    ask_price: float
    bid_price: float
    delta_a: float
    delta_b: float


class InventoryStrategy:
    """
    Avellaneda-Stoikov inventory-aware quoting strategy.

    Quotes are centred on the reservation price
    ``r_t = S_t - q_t * gamma * sigma^2 * (T - t)``,
    which shifts the mid-point to penalise inventory imbalance.

    Parameters
    ----------
    params : ModelParams
        Validated model parameters.
    gamma : float
        Risk-aversion coefficient.
    spread_mode : str, optional
        'table_faithful'   — constant half-spread (1/gamma)*ln(1+gamma/k).
        'equation_faithful'— time-varying half-spread from the full A&S formula.
    """

    def __init__(
        self,
        params: ModelParams,
        gamma: float,
        spread_mode: str = "table_faithful",
    ) -> None:
        params.validate()
        self.params = params
        self.gamma = gamma
        self.spread_mode = spread_mode
        # Pre-compute the time-invariant log term shared by both modes
        self._log_term = (2.0 / gamma) * np.log(1.0 + gamma / params.k)

    def _compute_eta(self, t: float) -> float:
        """
        Return the half-spread eta for time *t*.

        Parameters
        ----------
        t : float
            Current time (must satisfy 0 <= t <= T).

        Returns
        -------
        float
            Half-spread eta_t.
        """
        if self.spread_mode == "table_faithful":
            return self._log_term / 2.0
        else:  # equation_faithful
            time_to_maturity = self.params.T - t
            psi_t = (
                self.gamma * self.params.sigma ** 2 * time_to_maturity
                + self._log_term
            )
            return psi_t / 2.0

    def quote(self, S: float, q: float, t: float) -> QuoteResult:
        """
        Compute bid and ask quotes for the given market state.

        Parameters
        ----------
        S : float
            Current mid-price.
        q : float
            Current inventory.
        t : float
            Current time.

        Returns
        -------
        QuoteResult
            Full quoting information for this instant.
        """
        time_to_maturity = self.params.T - t
        r = S - q * self.gamma * self.params.sigma ** 2 * time_to_maturity
        eta = self._compute_eta(t)
        ask_price = r + eta
        bid_price = r - eta
        delta_a = ask_price - S
        delta_b = S - bid_price
        return QuoteResult(
            reservation_price=r,
            eta=eta,
            ask_price=ask_price,
            bid_price=bid_price,
            delta_a=delta_a,
            delta_b=delta_b,
        )


class SymmetricStrategy:
    """
    Symmetric quoting strategy (mid-price centred, no inventory adjustment).

    Quotes are centred on the current mid-price ``S_t`` regardless of
    inventory, using the same half-spread formula as :class:`InventoryStrategy`.
    The reservation price is returned as ``S_t`` for reference.

    Parameters
    ----------
    params : ModelParams
        Validated model parameters.
    gamma : float
        Risk-aversion coefficient (still governs spread width).
    spread_mode : str, optional
        'table_faithful'   — constant half-spread (1/gamma)*ln(1+gamma/k).
        'equation_faithful'— time-varying half-spread from the full A&S formula.
    """

    def __init__(
        self,
        params: ModelParams,
        gamma: float,
        spread_mode: str = "table_faithful",
    ) -> None:
        params.validate()
        self.params = params
        self.gamma = gamma
        self.spread_mode = spread_mode
        self._log_term = (2.0 / gamma) * np.log(1.0 + gamma / params.k)

    def _compute_eta(self, t: float) -> float:
        """
        Return the half-spread eta for time *t*.

        Parameters
        ----------
        t : float
            Current time.

        Returns
        -------
        float
            Half-spread eta_t.
        """
        if self.spread_mode == "table_faithful":
            return self._log_term / 2.0
        else:
            time_to_maturity = self.params.T - t
            psi_t = (
                self.gamma * self.params.sigma ** 2 * time_to_maturity
                + self._log_term
            )
            return psi_t / 2.0

    def quote(self, S: float, q: float, t: float) -> QuoteResult:
        """
        Compute bid and ask quotes for the given market state.

        Parameters
        ----------
        S : float
            Current mid-price.
        q : float
            Current inventory (unused for quote placement, retained for API
            symmetry with :class:`InventoryStrategy`).
        t : float
            Current time.

        Returns
        -------
        QuoteResult
            Full quoting information for this instant.
        """
        eta = self._compute_eta(t)
        ask_price = S + eta
        bid_price = S - eta
        delta_a = ask_price - S   # = eta
        delta_b = S - bid_price   # = eta
        return QuoteResult(
            reservation_price=S,
            eta=eta,
            ask_price=ask_price,
            bid_price=bid_price,
            delta_a=delta_a,
            delta_b=delta_b,
        )
