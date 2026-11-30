"""
Final statistical analysis.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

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

CONFIDENCE_LEVEL = 0.95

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


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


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


def welch_statistics(
    cartesian: list[float], joint: list[float]
) -> dict:
    """Primary unpaired Welch 95% CI for Cartesian minus joint-space."""
    nc, nj = len(cartesian), len(joint)

    if min(nc, nj) < 2 or not all(
        math.isfinite(x) for x in cartesian + joint
    ):
        raise ValueError(
            "Welch analysis requires at least two finite values per group."
        )

    mc, mj = mean(cartesian), mean(joint)
    sc, sj = stdev(cartesian), stdev(joint)

    vc, vj = sc**2 / nc, sj**2 / nj
    se = math.sqrt(vc + vj)
    difference = mc - mj

    if se == 0:
        raise ValueError(
            "Welch interval is undefined when both sample variances are zero."
        )

    df = (vc + vj)**2 / (
        vc**2 / (nc - 1) + vj**2 / (nj - 1)
    )

    critical_value = float(
        t.ppf((1 + CONFIDENCE_LEVEL) / 2, df)
    )

    return {
        "n_cartesian": nc,
        "n_joint": nj,
        "cartesian_mean": mc,
        "cartesian_sd": sc,
        "joint_mean": mj,
        "joint_sd": sj,
        "mean_difference_cartesian_minus_joint": difference,
        "standard_error": se,
        "degrees_of_freedom": df,
        "critical_t": critical_value,
        "difference_95_ci_low": difference - critical_value * se,
        "difference_95_ci_high": difference + critical_value * se,
    }


def paired_statistics(cartesian: list[float], joint: list[float]) -> dict:
    """
    Cartesian - Joint paired comparison across training seeds.
    """
    differences = [
        c - j
        for c, j in zip(cartesian, joint)
    ]

    n = len(differences)

    if len(cartesian) != len(joint) or n < 2:
        raise ValueError(
            "Paired analysis requires at least two matched observations."
        )

    critical_value = float(
        t.ppf((1 + CONFIDENCE_LEVEL) / 2, n - 1)
)

    diff_mean = mean(differences)
    diff_sd = stdev(differences)

    standard_error = diff_sd / math.sqrt(n)

    ci_low = diff_mean - critical_value * standard_error
    ci_high = diff_mean + critical_value * standard_error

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
    welch_rows = []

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

        welch_rows.append({
            "metric": metric,
            **welch_statistics(cartesian, joint)
        })
        stats = paired_statistics(cartesian, joint)

        statistical_rows.append(
            {
                "metric": metric,
                **stats,
            }
        )

    stats_path = RESULTS_DIR / "paired_statistical_comparison.csv"
    welch_path = RESULTS_DIR / "welch_statistical_comparison.csv"

    write_csv(welch_path, welch_rows)

    differences = [
        row["difference_success_rate"]
        for row in per_seed_rows
    ]

    leave_one_out = [
        {
            "excluded_seed": seed,
            "n_remaining_pairs": len(differences) - 1,
            "mean_difference_cartesian_minus_joint": mean(
                d for j, d in enumerate(differences) if j != i
            )
        }
        for i, seed in enumerate(SEEDS)
    ]

    write_csv(
        RESULTS_DIR / "leave_one_seed_pair_out.csv",
        leave_one_out
    )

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

    print("\nWELCH STATISTICAL COMPARISON (PRIMARY)")

    for row in welch_rows:
        print(
            f"{row['metric']}: "
            f"[{row['difference_95_ci_low']:.6f}, "
            f"{row['difference_95_ci_high']:.6f}]"
        )

    print(f"Wrote: {welch_path}")

    print("\nPAIRED STATISTICAL COMPARISON (SENSITIVITY CHECK)")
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