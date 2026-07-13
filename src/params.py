"""Model parameters for the Avellaneda-Stoikov market-making simulation."""

from dataclasses import dataclass
import numpy as np


@dataclass
class ModelParams:
    """
    Parameters for the Avellaneda-Stoikov (2008) market-making model.

    Attributes
    ----------
    S0 : float
        Initial mid-price of the asset.
    T : float
        Terminal time horizon (in years or normalised units).
    sigma : float
        Volatility of the mid-price process.
    dt : float
        Length of each discrete time step.
    q0 : int
        Initial inventory held by the market-maker.
    X0 : float
        Initial cash balance of the market-maker.
    A : float
        Intensity scale parameter of the Poisson arrival process.
    k : float
        Intensity decay parameter (sensitivity of arrival rate to spread).
    N_paths : int
        Number of Monte Carlo paths to simulate.
    """

    S0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    q0: int = 0
    X0: float = 0.0
    A: float = 140.0
    k: float = 1.5
    N_paths: int = 1000

    @property
    def n_steps(self) -> int:
        """Return the number of discrete time steps int(T / dt)."""
        return int(self.T / self.dt)

    @property
    def time_grid(self) -> np.ndarray:
        """
        Return the time grid as a 1-D array of shape (n_steps + 1,).

        Values are [0, dt, 2*dt, ..., T].
        """
        return np.linspace(0.0, self.T, self.n_steps + 1)

    def validate(self) -> None:
        """
        Validate that all model parameters are strictly positive where required.

        Raises
        ------
        AssertionError
            If any of dt, T, sigma, A, k, or N_paths is non-positive.
        """
        assert self.dt > 0, "dt must be positive"
        assert self.T > 0, "T must be positive"
        assert self.sigma > 0, "sigma must be positive"
        assert self.A > 0, "A must be positive"
        assert self.k > 0, "k must be positive"
        assert self.N_paths > 0, "N_paths must be positive"
