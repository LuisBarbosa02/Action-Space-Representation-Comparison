"""
Final statistical analysis.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

from config import RESULTS_DIR, SEEDS

# =========
# Constants
# =========
MODEL = "final"

METRICS = (
    "success_rate",
    "mean_final_placement_error_m",
    "mean_success_steps",
    "mean_success_time_s",
    "mean_success_ee_trajectory_length_m",
    "mean_success_object_trajectory_length_m",
)

T_CRIT_95_DF4 = 2.776445

# ----------------
# Helper Functions
# ----------------
def read_single_row(path: Path) -> dict:
    with path.open("r", newline="", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def read_summary(mode: str, seed: int) -> dict:
    path = (
        RESULTS_DIR
        / mode
        / f"seed_{seed}_{MODEL}_summary.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    return read_single_row(path)

# =========
# Functions
# =========
def learning_auc(mode: str, seed: int) -> float:
    """
    Normalized area under the success-rate learning curve.

    AUC = 0 means success was always 0.
    AUC = 1 means success was always 1.
    """
    path = RESULTS_DIR / mode / f"seed_{seed}_learning_curve.csv"

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    steps = [float(row["timesteps"]) for row in rows]
    success = [float(row["success_rate"]) for row in rows]

    if len(steps) < 2:
        raise ValueError(f"Not enough learning-curve points in {path}")

    area = 0.0

    for i in range(1, len(steps)):
        width = steps[i] - steps[i - 1]
        average_height = (success[i] + success[i - 1]) / 2.0
        area += width * average_height

    total_width = steps[-1] - steps[0]

    return area / total_width


def paired_statistics(cartesian: list[float], joint: list[float]) -> dict:
    """
    Cartesian - Joint paired comparison across training seeds.
    """
    differences = [
        c - j
        for c, j in zip(cartesian, joint)
    ]

    n = len(differences)

    diff_mean = mean(differences)
    diff_sd = stdev(differences)

    standard_error = diff_sd / math.sqrt(n)

    ci_low = diff_mean - T_CRIT_95_DF4 * standard_error
    ci_high = diff_mean + T_CRIT_95_DF4 * standard_error

    # Paired Cohen's dz.
    cohens_dz = (
        diff_mean / diff_sd
        if diff_sd > 0
        else math.nan
    )

    return {
        "n_pairs": n,
        "cartesian_mean": mean(cartesian),
        "cartesian_sd": stdev(cartesian),
        "joint_mean": mean(joint),
        "joint_sd": stdev(joint),
        "mean_difference_cartesian_minus_joint": diff_mean,
        "difference_95_ci_low": ci_low,
        "difference_95_ci_high": ci_high,
        "cohens_dz": cohens_dz,
    }


def main() -> None:
    per_seed_rows = []

    cartesian_summaries = {}
    joint_summaries = {}

    for seed in SEEDS:
        cartesian_summaries[seed] = read_summary("cartesian", seed)
        joint_summaries[seed] = read_summary("joint", seed)

        row = {"seed": seed}

        for metric in METRICS:
            cartesian_value = float(cartesian_summaries[seed][metric])
            joint_value = float(joint_summaries[seed][metric])

            row[f"cartesian_{metric}"] = cartesian_value
            row[f"joint_{metric}"] = joint_value
            row[f"difference_{metric}"] = cartesian_value - joint_value

        cart_auc = learning_auc("cartesian", seed)
        joint_auc = learning_auc("joint", seed)

        row["cartesian_success_auc"] = cart_auc
        row["joint_success_auc"] = joint_auc
        row["difference_success_auc"] = cart_auc - joint_auc

        per_seed_rows.append(row)

    per_seed_path = RESULTS_DIR / "per_seed_final_comparison.csv"

    with per_seed_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(per_seed_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_seed_rows)

    statistical_rows = []

    analysis_metrics = list(METRICS) + ["success_auc"]

    for metric in analysis_metrics:

        if metric == "success_auc":
            cartesian = [
                learning_auc("cartesian", seed)
                for seed in SEEDS
            ]
            joint = [
                learning_auc("joint", seed)
                for seed in SEEDS
            ]

        else:
            cartesian = [
                float(cartesian_summaries[seed][metric])
                for seed in SEEDS
            ]
            joint = [
                float(joint_summaries[seed][metric])
                for seed in SEEDS
            ]

        stats = paired_statistics(cartesian, joint)

        statistical_rows.append(
            {
                "metric": metric,
                **stats,
            }
        )

    stats_path = RESULTS_DIR / "paired_statistical_comparison.csv"

    with stats_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(statistical_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(statistical_rows)

    print("\nPER-SEED RESULTS")
    print("=" * 72)

    for row in per_seed_rows:
        print(
            f"seed={row['seed']} | "
            f"success: "
            f"Cartesian={row['cartesian_success_rate']:.3f}, "
            f"Joint={row['joint_success_rate']:.3f} | "
            f"AUC: "
            f"Cartesian={row['cartesian_success_auc']:.3f}, "
            f"Joint={row['joint_success_auc']:.3f}"
        )

    print("\nPAIRED STATISTICAL COMPARISON")
    print("=" * 72)

    for row in statistical_rows:
        print(f"\n{row['metric']}")
        print(
            f"  Cartesian: "
            f"{row['cartesian_mean']:.4f} ± "
            f"{row['cartesian_sd']:.4f}"
        )
        print(
            f"  Joint:     "
            f"{row['joint_mean']:.4f} ± "
            f"{row['joint_sd']:.4f}"
        )
        print(
            f"  Difference (C - J): "
            f"{row['mean_difference_cartesian_minus_joint']:.4f}"
        )
        print(
            f"  95% CI: "
            f"[{row['difference_95_ci_low']:.4f}, "
            f"{row['difference_95_ci_high']:.4f}]"
        )
        print(
            f"  Cohen's dz: "
            f"{row['cohens_dz']:.4f}"
        )

    print(f"\nWrote: {per_seed_path}")
    print(f"Wrote: {stats_path}")

# ===
# Run
# ===
if __name__ == "__main__":
    main()