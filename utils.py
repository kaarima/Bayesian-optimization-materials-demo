from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

from math import erf
import numpy as np


Array = np.ndarray


def set_global_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def ensure_2d_x(x: Array) -> Array:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def standard_normal_pdf(z: Array) -> Array:
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * (z**2))


def standard_normal_cdf(z: Array) -> Array:
    # Numeric approximation via erf; avoids scipy dependency.
    z = np.asarray(z, dtype=float)
    # math.erf is scalar; vectorize for numpy arrays.
    v_erf = np.vectorize(erf)
    return 0.5 * (1.0 + v_erf(z / np.sqrt(2.0)))


@dataclass(frozen=True)
class Bounds1D:
    lo: float
    hi: float

    def sample_uniform(self, rng: np.random.Generator, n: int) -> Array:
        return rng.uniform(self.lo, self.hi, size=(int(n), 1))

    def linspace(self, n: int) -> Array:
        return np.linspace(self.lo, self.hi, int(n)).reshape(-1, 1)

