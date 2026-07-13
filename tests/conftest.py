import pytest
import numpy as np


@pytest.fixture
def model_params():
    return {
        'S0': 100.0, 'T': 1.0, 'sigma': 2.0, 'dt': 0.005,
        'q0': 0, 'X0': 0.0, 'A': 140.0, 'k': 1.5
    }


@pytest.fixture
def gammas():
    return [0.01, 0.1, 0.5]
