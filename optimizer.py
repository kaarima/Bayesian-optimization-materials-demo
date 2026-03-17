from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Tuple

import numpy as np

from acquisition import EIConfig, UCBConfig, expected_improvement, upper_confidence_bound
from gp_model import GPConfig, GPModel
from utils import Array, Bounds1D, ensure_2d_x


@dataclass
class BOConfig:
    bounds: Bounds1D
    init_points: int = 5
    iterations: int = 20
    candidate_points: int = 800
    acquisition: Literal["ei", "ucb"] = "ei"
    ei: EIConfig = field(default_factory=lambda: EIConfig(xi=0.02))
    ucb: UCBConfig = field(default_factory=lambda: UCBConfig(kappa=2.0))
    gp: GPConfig = field(default_factory=GPConfig)
    noise_std: float = 0.05  # observation noise in the synthetic "experiment"


@dataclass
class BOState:
    x: Array  # shape [n, 1]
    y: Array  # shape [n]
    x_next: Optional[Array] = None
    acq_values: Optional[Array] = None


class BayesianOptimizer1D:
    """
    1D Bayesian Optimization loop (maximize).
    """

    def __init__(self, f: Callable[[Array], Array], config: BOConfig, rng: np.random.Generator) -> None:
        self.f = f
        self.config = config
        self.rng = rng
        self.gp = GPModel(self.config.gp)

    def initialize(self) -> BOState:
        x0 = self.config.bounds.sample_uniform(self.rng, self.config.init_points)
        y0 = self._observe(x0)
        return BOState(x=x0, y=y0)

    def step(self, state: BOState) -> BOState:
        # Fit surrogate
        self.gp.fit(state.x, state.y)

        # Candidate set for acquisition maximization
        x_cand = self.config.bounds.linspace(self.config.candidate_points)
        mu, std = self.gp.predict(x_cand)

        y_best = float(np.max(state.y))
        if self.config.acquisition == "ei":
            acq = expected_improvement(mu, std, y_best=y_best, config=self.config.ei)
        else:
            acq = upper_confidence_bound(mu, std, config=self.config.ucb)

        best_idx = int(np.argmax(acq))
        x_next = x_cand[best_idx : best_idx + 1, :]  # keep shape [1,1]
        y_next = self._observe(x_next)

        x_new = np.vstack([state.x, x_next])
        y_new = np.concatenate([state.y, y_next.reshape(-1)])
        return BOState(x=x_new, y=y_new, x_next=x_next, acq_values=acq)

    def run(self) -> List[BOState]:
        history: List[BOState] = []
        state = self.initialize()
        history.append(state)
        for _ in range(int(self.config.iterations)):
            state = self.step(state)
            history.append(state)
        return history

    def _observe(self, x: Array) -> Array:
        x2 = ensure_2d_x(x)
        y_true = np.asarray(self.f(x2), dtype=float).reshape(-1)
        noise = self.rng.normal(0.0, float(self.config.noise_std), size=y_true.shape)
        return y_true + noise

