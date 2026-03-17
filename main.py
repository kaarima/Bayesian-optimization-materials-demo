from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from gp_model import GPConfig, GPModel
from optimizer import BOConfig, BayesianOptimizer1D
from utils import Bounds1D, Array, set_global_seed


def synthetic_material_property(x: Array) -> Array:
    """
    Multimodal 1D landscape (unknown "material property").
    Think of x as a composition/process parameter; y is measured performance.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    # Two peaks + a gentle trend + oscillations -> a realistic "bumpy" landscape.
    peak1 = 1.2 * np.exp(-0.5 * ((x - 2.0) / 0.45) ** 2)
    peak2 = 0.9 * np.exp(-0.5 * ((x - 4.3) / 0.65) ** 2)
    wiggle = 0.18 * np.sin(3.0 * x) + 0.10 * np.cos(5.2 * x)
    trend = 0.06 * (x - 3.0)
    return peak1 + peak2 + wiggle + trend


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bayesian Optimization for Materials Design (1D demo)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--init-points", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--acq", choices=["ei", "ucb"], default="ei")
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--save", default="", help="Optional path to save the final figure (e.g., outputs/bo.png)")
    return p.parse_args()


def plot_state(
    ax,
    x_grid: Array,
    y_true: Array,
    x_obs: Array,
    y_obs: Array,
    mu: Array,
    std: Array,
    title: str,
) -> None:
    ax.clear()
    ax.plot(x_grid, y_true, color="#222222", linewidth=2.0, label="True function")
    ax.plot(x_grid, mu, color="#1f77b4", linewidth=2.0, label="GP mean")
    ax.fill_between(
        x_grid.reshape(-1),
        (mu - 2 * std).reshape(-1),
        (mu + 2 * std).reshape(-1),
        color="#1f77b4",
        alpha=0.18,
        label="Uncertainty (±2σ)",
    )
    ax.scatter(x_obs.reshape(-1), y_obs.reshape(-1), color="#d62728", s=35, zorder=4, label="Samples")
    ax.set_title(title)
    ax.set_xlabel("Design parameter x")
    ax.set_ylabel("Measured property y")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)


def main() -> None:
    args = parse_args()
    rng = set_global_seed(args.seed)

    bounds = Bounds1D(lo=0.0, hi=6.0)
    bo_cfg = BOConfig(
        bounds=bounds,
        init_points=args.init_points,
        iterations=args.iters,
        candidate_points=900,
        acquisition=args.acq,
        noise_std=args.noise_std,
        gp=GPConfig(random_state=args.seed),
    )

    bo = BayesianOptimizer1D(f=synthetic_material_property, config=bo_cfg, rng=rng)
    history = bo.run()

    # Build a dense grid for plotting the ground truth and GP.
    x_grid = bounds.linspace(900)
    y_true = synthetic_material_property(x_grid)

    # Plot snapshots: initial, mid, final.
    snapshot_ids = sorted(set([0, len(history) // 2, len(history) - 1]))
    fig, axes = plt.subplots(1, len(snapshot_ids), figsize=(16, 4.8), sharey=True)
    if len(snapshot_ids) == 1:
        axes = [axes]

    for ax, idx in zip(axes, snapshot_ids):
        st = history[idx]
        gp = GPModel(bo_cfg.gp)
        gp.fit(st.x, st.y)
        mu, std = gp.predict(x_grid)

        best_y = float(np.max(st.y))
        best_x = float(st.x[int(np.argmax(st.y))])
        title = f"Iter {max(0, idx - 1)}  | best y={best_y:.3f} @ x={best_x:.2f}"
        plot_state(ax, x_grid, y_true, st.x, st.y, mu, std, title=title)

    fig.suptitle(f"Bayesian Optimization ({args.acq.upper()}) on a synthetic materials landscape", fontsize=14)
    fig.tight_layout()

    # Progress plot: best-so-far.
    best_so_far = []
    for st in history:
        best_so_far.append(float(np.max(st.y)))

    fig2, ax2 = plt.subplots(figsize=(7.2, 4.2))
    ax2.plot(best_so_far, marker="o", linewidth=2.0)
    ax2.set_title("Optimization progress (best observed value so far)")
    ax2.set_xlabel("Iteration (including init samples)")
    ax2.set_ylabel("Best observed y")
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()

    if args.save:
        from pathlib import Path

        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out.with_name(out.stem + "_surrogate.png"), dpi=160)
        fig2.savefig(out.with_name(out.stem + "_progress.png"), dpi=160)

    plt.show()


if __name__ == "__main__":
    main()

