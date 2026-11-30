"""
Visualize learning curves.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from config import ACTION_MODES, PLOTS_DIR, RESULTS_DIR, SEEDS


# ----------------
# Helper Functions
# ----------------
def read_curve(path: Path):
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def collect_metric(mode: str, metric: str):
    curves = []
    common_steps = None

    for seed in SEEDS:
        rows = read_curve(RESULTS_DIR / mode / f"seed_{seed}_learning_curve.csv")
        steps = np.array([int(float(r["timesteps"])) for r in rows], dtype=int)
        vals = np.array([float(r[metric]) for r in rows], dtype=float)

        if common_steps is None:
            common_steps = steps
        elif not np.array_equal(common_steps, steps):
            raise ValueError("Learning-curve timesteps differ across seeds.")

        curves.append(vals)

    data = np.vstack(curves)
    return common_steps, np.mean(data, axis=0), np.std(data, axis=0, ddof=1)

# =========
# Functions
# =========
def make_plot(metric: str, ylabel: str, filename: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    for mode in ACTION_MODES:
        steps, avg, std = collect_metric(mode, metric)
        ax.plot(steps, avg, label=mode.capitalize())
        ax.fill_between(steps, avg - std, avg + std, alpha=0.2)

    ax.set_xlabel("Training environment steps")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    make_plot("success_rate", "Evaluation success rate", "learning_success_rate.png")
    make_plot("mean_reward", "Mean evaluation return", "learning_mean_reward.png")
    make_plot("mean_episode_steps", "Mean episode steps", "learning_episode_steps.png")


# ===
# Run
# ===
if __name__ == "__main__":
    main()
