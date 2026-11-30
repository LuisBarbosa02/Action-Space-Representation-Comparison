"""
Final evaluation of trained models.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stable_baselines3 import SAC

from config import (
    ACTION_MODES,
    FINAL_EVAL_SEED_BASE,
    MODELS_DIR,
    N_FINAL_EVAL_EPISODES,
    RESULTS_DIR,
    SEEDS,
    TRAIN_RENDER_MODE,
)
from environment import make_env
from metrics import evaluate_model, write_dict_rows_csv


# ---------------
# Helper Function
# ---------------
def model_path(action_mode: str, seed: int, which: str) -> Path:
    name = "best_model" if which == "best" else "final_model"
    return MODELS_DIR / action_mode / f"seed_{seed}" / f"{name}.zip"


# ===========
# Evaluations
# ===========
def evaluate_one(
    action_mode: str,
    seed: int,
    episodes: int = N_FINAL_EVAL_EPISODES,
    which: str = "final",
):
    path = model_path(action_mode, seed, which)
    if not path.exists():
        raise FileNotFoundError(path)

    env = make_env(
        action_mode=action_mode,
        seed=FINAL_EVAL_SEED_BASE,
        render_mode=TRAIN_RENDER_MODE,
    )
    model = SAC.load(str(path), env=env)

    summary, episode_rows = evaluate_model(
        model=model,
        env=env,
        n_episodes=episodes,
        seed_base=FINAL_EVAL_SEED_BASE,
        deterministic=True,
    )
    env.close()

    summary = {
        "action_mode": action_mode,
        "training_seed": seed,
        "model": which,
        **summary,
    }

    out_dir = RESULTS_DIR / action_mode
    out_dir.mkdir(parents=True, exist_ok=True)

    episode_path = out_dir / f"seed_{seed}_{which}_episodes.csv"
    write_dict_rows_csv(episode_path, episode_rows)

    summary_path = out_dir / f"seed_{seed}_{which}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("\n" + "=" * 72)
    print(f"FINAL EVALUATION: {action_mode.upper()} / seed {seed}")
    print("=" * 72)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("=" * 72)

    return summary


def evaluate_all(episodes: int, which: str, skip_missing: bool = False):
    rows = []
    missing = []

    for action_mode in ACTION_MODES:
        for seed in SEEDS:
            path = model_path(action_mode, seed, which)
            if not path.exists():
                if skip_missing:
                    missing.append(str(path))
                    print(f"SKIPPING MISSING MODEL: {path}")
                    continue
                raise FileNotFoundError(path)
            rows.append(evaluate_one(action_mode, seed, episodes, which))

    if not rows:
        raise SystemExit("No trained models were found for evaluation.")

    output = RESULTS_DIR / f"all_{which}_summaries.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCombined final summary written to: {output}")
    if missing:
        print(f"WARNING: {len(missing)} configured model(s) were missing and skipped.")
        print("Do not use this partial file as the final thesis aggregate.")


# ----------
# Arg Parser
# ----------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=ACTION_MODES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", type=int, default=N_FINAL_EVAL_EPISODES)
    parser.add_argument("--model", choices=("best", "final"), default="final")
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="With --all, evaluate available models and warn about missing runs.",
    )
    return parser.parse_args()


# ===
# Run
# ===
if __name__ == "__main__":
    args = parse_args()
    if args.all:
        evaluate_all(args.episodes, args.model, args.skip_missing)
    else:
        if args.mode is None or args.seed is None:
            raise SystemExit("Use --all OR provide both --mode and --seed.")
        evaluate_one(args.mode, args.seed, args.episodes, args.model)