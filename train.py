"""
Perform a single training run.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from callbacks import FixedSeedEvaluationCallback
from config import (
    ACTION_MODES,
    CHECKPOINT_FREQ,
    DEVICE,
    EVAL_FREQ,
    EVAL_SEED_BASE,
    MODELS_DIR,
    N_EVAL_EPISODES,
    RESULTS_DIR,
    SAC_KWARGS,
    HER_KWARGS,
    TENSORBOARD_DIR,
    TOTAL_TIMESTEPS,
    TRAIN_RENDER_MODE,
)
from environment import make_env, print_environment_information


# ----------------
# Helper Functions
# ----------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_directory(action_mode: str, seed: int) -> Path:
    return MODELS_DIR / action_mode / f"seed_{seed}"


# ========
# Training
# ========
def train_one(
    action_mode: str,
    seed: int,
    total_timesteps: int = TOTAL_TIMESTEPS,
    overwrite: bool = False,
) -> Path:
    action_mode = action_mode.lower()
    if action_mode not in ACTION_MODES:
        raise ValueError(f"action_mode must be one of {ACTION_MODES}")

    seed_everything(seed)

    run_dir = run_directory(action_mode, seed)
    final_model_path = run_dir / "final_model"
    best_model_path = run_dir / "best_model"
    metadata_path = run_dir / "run_metadata.json"
    eval_log_path = RESULTS_DIR / action_mode / f"seed_{seed}_learning_curve.csv"
    monitor_path = RESULTS_DIR / action_mode / f"seed_{seed}.monitor.csv"
    checkpoint_dir = run_dir / "checkpoints"

    if final_model_path.with_suffix(".zip").exists() and not overwrite:
        raise FileExistsError(
            f"Final model already exists: {final_model_path}.zip\n"
            "Use --overwrite only if you intentionally want to replace it."
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    eval_log_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove the old evaluation log when intentionally re-running.
    if overwrite and eval_log_path.exists():
        eval_log_path.unlink()

    train_env = make_env(
        action_mode=action_mode,
        seed=seed,
        render_mode=TRAIN_RENDER_MODE,
    )
    train_env = Monitor(train_env, filename=str(monitor_path))

    eval_env = make_env(
        action_mode=action_mode,
        seed=EVAL_SEED_BASE,
        render_mode=TRAIN_RENDER_MODE,
    )

    print_environment_information(train_env, action_mode)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = SAC(
        policy="MultiInputPolicy",
        env=train_env,
        seed=seed,
        verbose=1,
        device=DEVICE,
        tensorboard_log=str(TENSORBOARD_DIR / action_mode / f"seed_{seed}"),
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=HER_KWARGS,
        **SAC_KWARGS,
    )

    eval_callback = FixedSeedEvaluationCallback(
        eval_env=eval_env,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        seed_base=EVAL_SEED_BASE,
        log_path=eval_log_path,
        best_model_path=best_model_path,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=str(checkpoint_dir),
        name_prefix=f"sac_{action_mode}_seed_{seed}",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    start = time.perf_counter()
    model.learn(total_timesteps=int(total_timesteps), callback=callbacks, progress_bar=False)
    elapsed = time.perf_counter() - start

    model.save(str(final_model_path))
    train_env.close()

    metadata = {
        "action_mode": action_mode,
        "seed": seed,
        "total_timesteps": int(total_timesteps),
        "training_wall_time_s": elapsed,
        "training_steps_per_second": float(total_timesteps / elapsed),
        "device_requested": DEVICE,
        "cuda_available": bool(torch.cuda.is_available()),
        "action_space_shape": list(model.action_space.shape),
        "sac_kwargs": SAC_KWARGS,
        "replay_buffer": "HerReplayBuffer",
        "her_kwargs": HER_KWARGS
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 72)
    print("TRAINING FINISHED")
    print("=" * 72)
    print(f"Action representation: {action_mode}")
    print(f"Seed: {seed}")
    print(f"Training steps: {total_timesteps:,}")
    print(f"Training time: {elapsed:.2f} seconds ({elapsed / 60:.2f} minutes)")
    print(f"Steps per second: {total_timesteps / elapsed:.2f}")
    print(f"Final model: {final_model_path}.zip")
    print(f"Best model: {best_model_path}.zip")
    print("=" * 72)

    return final_model_path.with_suffix(".zip")


# ----------
# Arg Parser
# ----------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=ACTION_MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# ===
# Run
# ===
if __name__ == "__main__":
    args = parse_args()
    train_one(
        action_mode=args.mode,
        seed=args.seed,
        total_timesteps=args.steps,
        overwrite=args.overwrite,
    )