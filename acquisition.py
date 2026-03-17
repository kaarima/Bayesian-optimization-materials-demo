from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

from utils import Array, standard_normal_cdf, standard_normal_pdf


@dataclass(frozen=True)
class EIConfig:
    xi: float = 0.01  # exploration parameter; larger -> more exploration


def expected_improvement(
    mean: Array,
    std: Array,
    y_best: float,
    config: EIConfig = EIConfig(),
) -> Array:
    """
    Expected Improvement for maximization.

    EI(x) = E[max(0, f(x) - y_best - xi)]
          = (mu - y_best - xi) * Phi(z) + sigma * phi(z)
    with z = (mu - y_best - xi) / sigma
    """
    mu = np.asarray(mean, dtype=float)
    sigma = np.maximum(np.asarray(std, dtype=float), 1e-12)
    imp = mu - float(y_best) - float(config.xi)
    z = imp / sigma
    return imp * standard_normal_cdf(z) + sigma * standard_normal_pdf(z)


@dataclass(frozen=True)
class UCBConfig:
    kappa: float = 2.0


def upper_confidence_bound(mean: Array, std: Array, config: UCBConfig = UCBConfig()) -> Array:
    mu = np.asarray(mean, dtype=float)
    sigma = np.asarray(std, dtype=float)
    return mu + float(config.kappa) * sigma

