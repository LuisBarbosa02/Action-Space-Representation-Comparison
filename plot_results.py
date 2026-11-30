"""
Visualize learning curves.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from config import (
    ACTION_MODES,
    PLOTS_DIR,
    RESULTS_DIR,
    SEEDS,
    SUCCESS_THRESHOLD,
    TOTAL_TIMESTEPS,
)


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


def export_success_curve():
    """Export every checkpoint, mean, sample SD and range across training seeds."""
    rows = []

    for mode in ACTION_MODES:
        steps, avg, sd = collect_metric(mode, "success_rate")

        curves = np.vstack([
            [
                float(r["success_rate"])
                for r in read_curve(
                    RESULTS_DIR / mode /
                    f"seed_{seed}_learning_curve.csv"
                )
            ]
            for seed in SEEDS
        ])

        for i, step in enumerate(steps):
            rows.append({
                "action_mode": mode,
                "timesteps": int(step),
                "mean_success_rate": float(avg[i]),
                "sample_sd": float(sd[i]),
                "min_success_rate": float(curves[:, i].min()),
                "max_success_rate": float(curves[:, i].max()),
                **{
                    f"seed_{seed}_success_rate": float(curves[j, i])
                    for j, seed in enumerate(SEEDS)
                }
            })

    path = RESULTS_DIR / "learning_success_rate_across_seeds.csv"

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


# =========
# Functions
# =========
def plot_success_curve():
    """Figure 1: percentage scale, sample SD shading and 80% threshold."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.4))

    labels = {
        "cartesian": "Cartesian control",
        "joint": "Joint-space control"
    }

    for mode in ACTION_MODES:
        steps, avg, sd = collect_metric(mode, "success_rate")

        line, = ax.plot(
            steps, avg * 100,
            linewidth=2.2,
            label=labels[mode]
        )

        ax.fill_between(
            steps,
            (avg - sd) * 100,
            (avg + sd) * 100,
            color=line.get_color(),
            alpha=0.17
        )

    ax.axhline(
        SUCCESS_THRESHOLD * 100,
        color="tab:blue",
        linestyle="--",
        alpha=0.7,
        label=f"{SUCCESS_THRESHOLD:.0%} success threshold"
    )

    ax.set(
        xlabel="Training environment steps",
        ylabel="Evaluation success rate (%)",
        xlim=(0, TOTAL_TIMESTEPS),
        ylim=(0, 100)
    )

    ax.ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(6, 6),
        useMathText=True
    )

    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "learning_success_rate.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_final_metric(
    metric: str,
    scale: float,
    ylabel: str,
    filename: str
):
    """Figures 2 and 3: grouped bars for final fixed-budget policies."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))

    x = np.arange(len(SEEDS))
    width = 0.35

    labels = {
        "cartesian": "Cartesian (4D)",
        "joint": "Joint-space (8D)"
    }

    maximum = 0.0

    for i, mode in enumerate(ACTION_MODES):
        vals = []

        for seed in SEEDS:
            with (
                RESULTS_DIR / mode /
                f"seed_{seed}_final_summary.csv"
            ).open(newline="", encoding="utf-8") as f:
                vals.append(
                    float(next(csv.DictReader(f))[metric]) * scale
                )

        bars = ax.bar(
            x + (i - 0.5) * width,
            vals,
            width,
            label=labels[mode]
        )

        ax.bar_label(
            bars, fmt="%.1f", padding=3, fontsize=9
        )

        maximum = max(maximum, max(vals))

    ax.set_xticks(
        x, labels=[str(seed) for seed in SEEDS]
    )

    ax.set(
        xlabel="Training seed",
        ylabel=ylabel,
        ylim=(0, maximum * 1.14)
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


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
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    export_success_curve()
    plot_success_curve()

    plot_final_metric(
        "success_rate",
        100,
        "Final success rate (%)",
        "final_task_success_rate.png"
    )

    plot_final_metric(
        "mean_final_placement_error_m",
        100,
        "Mean final placement error (cm)",
        "mean_final_placement_error.png"
    )

    make_plot(
        "mean_reward",
        "Mean evaluation return",
        "learning_mean_reward.png"
    )

    make_plot(
        "mean_episode_steps",
        "Mean episode steps",
        "learning_episode_steps.png"
    )


# ===
# Run
# ===
if __name__ == "__main__":
    main()
