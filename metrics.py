"""
Metrics used for evaluation.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np

# ====================
# Evaluation Functions
# ====================

# Calculates Euclidean distance
# d(a,b) = √[(a_1 – b_1)^2 + (a_2 – b_2)^2]
def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def evaluate_model(
    model,
    env: gym.Env,
    n_episodes: int,
    seed_base: int,
    deterministic: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """
    Evaluate model.

    Metrics:
    - success rate;
    - episode reward;
    - episode length;
    - completion time in simulated seconds;
    - final placement error;
    - end-effector trajectory length;
    - object trajectory length;
    """

    episode_rows: List[Dict[str, float]] = []
    sim_dt = float(env.unwrapped.sim.dt)

    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed_base + episode)

        terminated = False
        truncated = False
        episode_reward = 0.0
        steps = 0

        previous_ee = np.asarray(env.unwrapped.robot.get_ee_position(), dtype=float)
        previous_object = np.asarray(obs["achieved_goal"], dtype=float)

        ee_trajectory_length = 0.0
        object_trajectory_length = 0.0
        success = bool(info.get("is_success", False))

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            steps += 1
            episode_reward += float(reward)

            current_ee = np.asarray(env.unwrapped.robot.get_ee_position(), dtype=float)
            current_object = np.asarray(obs["achieved_goal"], dtype=float)

            ee_trajectory_length += _euclidean(current_ee, previous_ee)
            object_trajectory_length += _euclidean(current_object, previous_object)

            previous_ee = current_ee
            previous_object = current_object

            success = success or bool(info.get("is_success", False))

        final_error = _euclidean(obs["achieved_goal"], obs["desired_goal"])

        episode_rows.append(
            {
                "episode": episode,
                "seed": seed_base + episode,
                "success": float(success),
                "reward": float(episode_reward),
                "steps": float(steps),
                "simulated_time_s": float(steps * sim_dt),
                "final_placement_error_m": float(final_error),
                "ee_trajectory_length_m": float(ee_trajectory_length),
                "object_trajectory_length_m": float(object_trajectory_length),
            }
        )

    def values(key: str) -> np.ndarray:
        return np.asarray([row[key] for row in episode_rows], dtype=float)

    successes = values("success")
    rewards = values("reward")
    steps = values("steps")
    times = values("simulated_time_s")
    errors = values("final_placement_error_m")
    ee_paths = values("ee_trajectory_length_m")
    object_paths = values("object_trajectory_length_m")

    successful_mask = successes.astype(bool)

    summary: Dict[str, float] = {
        "n_episodes": float(n_episodes),
        "success_rate": float(np.mean(successes)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=0)),
        "mean_episode_steps": float(np.mean(steps)),
        "std_episode_steps": float(np.std(steps, ddof=0)),
        "mean_simulated_time_s": float(np.mean(times)),
        "mean_final_placement_error_m": float(np.mean(errors)),
        "std_final_placement_error_m": float(np.std(errors, ddof=0)),
        "mean_ee_trajectory_length_m": float(np.mean(ee_paths)),
        "mean_object_trajectory_length_m": float(np.mean(object_paths)),
    }

    if np.any(successful_mask):
        summary["mean_success_steps"] = float(np.mean(steps[successful_mask]))
        summary["mean_success_time_s"] = float(np.mean(times[successful_mask]))
        summary["mean_success_ee_trajectory_length_m"] = float(np.mean(ee_paths[successful_mask]))
        summary["mean_success_object_trajectory_length_m"] = float(np.mean(object_paths[successful_mask]))
    else:
        summary["mean_success_steps"] = float("nan")
        summary["mean_success_time_s"] = float("nan")
        summary["mean_success_ee_trajectory_length_m"] = float("nan")
        summary["mean_success_object_trajectory_length_m"] = float("nan")

    return summary, episode_rows


# ----------------
# Helper Functions
# ----------------
def write_dict_rows_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_dict_row_csv(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
