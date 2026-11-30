"""
Run the complete experiment.

The runner is resumable by default: runs with an existing final_model.zip.
If --overwrite is supplied, it starts from the very beginning.
"""

from __future__ import annotations

import argparse

from config import ACTION_MODES, MODELS_DIR, SEEDS, TOTAL_TIMESTEPS
from train import train_one


# ---------------
# Helper Function
# ---------------
def final_model_exists(action_mode: str, seed: int) -> bool:
    return (MODELS_DIR / action_mode / f"seed_{seed}" / "final_model.zip").exists()


# ==========
# Experiment
# ==========
def main(steps: int, overwrite: bool) -> None:
    total_runs = len(ACTION_MODES) * len(SEEDS)
    current = 0

    for action_mode in ACTION_MODES:
        for seed in SEEDS:
            current += 1
            print("\n" + "#" * 80)
            print(f"RUN {current}/{total_runs}: {action_mode.upper()} / seed {seed}")
            print("#" * 80)

            if final_model_exists(action_mode, seed) and not overwrite:
                print("SKIPPED: final_model.zip already exists. Use --overwrite to rerun.")
                continue

            train_one(
                action_mode=action_mode,
                seed=seed,
                total_timesteps=steps,
                overwrite=overwrite,
            )


# ===
# Run
# ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args.steps, args.overwrite)