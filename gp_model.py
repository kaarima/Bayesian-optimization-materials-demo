from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from utils import Array, ensure_2d_x


@dataclass
class GPConfig:
    nu: float = 2.5
    length_scale: float = 0.8
    signal_variance: float = 1.0
    noise_variance: float = 1e-6
    normalize_y: bool = True
    n_restarts_optimizer: int = 5
    random_state: int = 0


class GPModel:
    """
    Thin wrapper around scikit-learn's GaussianProcessRegressor.
    """

    def __init__(self, config: GPConfig) -> None:
        self.config = config
        kernel = (
            ConstantKernel(self.config.signal_variance, (1e-3, 1e3))
            * Matern(length_scale=self.config.length_scale, nu=self.config.nu)
            + WhiteKernel(noise_level=self.config.noise_variance, noise_level_bounds=(1e-10, 1e-1))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=self.config.normalize_y,
            n_restarts_optimizer=self.config.n_restarts_optimizer,
            random_state=self.config.random_state,
        )
        self._is_fit = False

    def fit(self, x: Array, y: Array) -> None:
        x2 = ensure_2d_x(x)
        y1 = np.asarray(y, dtype=float).reshape(-1)
        self.gp.fit(x2, y1)
        self._is_fit = True

    def predict(self, x: Array) -> Tuple[Array, Array]:
        if not self._is_fit:
            raise RuntimeError("GPModel must be fit before predict().")
        x2 = ensure_2d_x(x)
        mean, std = self.gp.predict(x2, return_std=True)
        return mean.reshape(-1), std.reshape(-1)

    @property
    def kernel_(self):
        return self.gp.kernel_

