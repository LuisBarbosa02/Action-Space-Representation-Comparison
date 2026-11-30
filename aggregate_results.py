"""
Aggregate experiment results.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

from config import ACTION_MODES, RESULTS_DIR, SEEDS, SUCCESS_THRESHOLD


# ========
# Constant
# ========
METRICS = (
    "success_rate",
    "mean_reward",
    "mean_episode_steps",
    "mean_success_steps",
    "mean_success_time_s",
    "mean_final_placement_error_m",
    "mean_ee_trajectory_length_m",
    "mean_object_trajectory_length_m",
    "mean_success_ee_trajectory_length_m",
    "mean_success_object_trajectory_length_m",
)


# ----------------
# Helper Functions
# ----------------
def read_single_row(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def first_threshold_step(curve_path: Path, threshold: float):
    with curve_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if float(row["success_rate"]) >= threshold:
                return int(float(row["timesteps"]))
    return math.nan


def valid_numbers(values):
    return [v for v in values if not math.isnan(v)]


# ========
# Function
# ========
def main(model_choice: str = "best"):
    aggregate_rows = []
    threshold_rows = []

    for mode in ACTION_MODES:
        summaries = []
        threshold_steps = []

        for seed in SEEDS:
            summary_path = RESULTS_DIR / mode / f"seed_{seed}_{model_choice}_summary.csv"
            curve_path = RESULTS_DIR / mode / f"seed_{seed}_learning_curve.csv"

            if not summary_path.exists():
                raise FileNotFoundError(
                    f"Missing {summary_path}. Run evaluate.py --all first."
                )

            row = read_single_row(summary_path)
            summaries.append(row)

            step = first_threshold_step(curve_path, SUCCESS_THRESHOLD)
            threshold_steps.append(step)
            threshold_rows.append(
                {
                    "action_mode": mode,
                    "seed": seed,
                    "success_threshold": SUCCESS_THRESHOLD,
                    "first_timesteps_at_threshold": step,
                }
            )

        aggregate = {"action_mode": mode, "n_seeds": len(SEEDS)}

        for metric in METRICS:
            vals = [float(row[metric]) for row in summaries]
            vals = valid_numbers(vals)
            aggregate[f"{metric}_mean_across_seeds"] = mean(vals) if vals else math.nan
            aggregate[f"{metric}_std_across_seeds"] = stdev(vals) if len(vals) > 1 else 0.0 if vals else math.nan

        threshold_valid = valid_numbers(threshold_steps)
        aggregate["threshold_success"] = SUCCESS_THRESHOLD
        aggregate["seeds_reaching_threshold"] = len(threshold_valid)
        aggregate["steps_to_threshold_mean"] = mean(threshold_valid) if threshold_valid else math.nan
        aggregate["steps_to_threshold_std"] = (
            stdev(threshold_valid) if len(threshold_valid) > 1 else 0.0 if threshold_valid else math.nan
        )

        aggregate_rows.append(aggregate)

    out = RESULTS_DIR / f"aggregate_{model_choice}_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    threshold_out = RESULTS_DIR / "steps_to_success_threshold.csv"
    with threshold_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(threshold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(threshold_rows)

    print(f"Wrote: {out}")
    print(f"Wrote: {threshold_out}")

    print("\nSUMMARY")
    for row in aggregate_rows:
        print("\n", row["action_mode"].upper())
        for key, value in row.items():
            if key != "action_mode":
                print(f"  {key}: {value}")


# ===
# Run
# ===
if __name__ == "__main__":
    main("final")