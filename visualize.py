"""
Visualize a trained robot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import SAC

from config import (
    ACTION_MODES,
    FINAL_EVAL_SEED_BASE,
    MODELS_DIR,
    OUTPUT_DIR,
)
from environment import make_env


# ========
# Function
# ========
def main(
    mode: str,
    seed: int,
    episodes: int,
    which: str,
    fps: int,
) -> None:

    model_name = "best_model" if which == "best" else "final_model"

    model_path = (
        MODELS_DIR
        / mode
        / f"seed_{seed}"
        / f"{model_name}.zip"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    video_dir = OUTPUT_DIR / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path = (
        video_dir
        / f"{mode}_seed_{seed}_{which}.mp4"
    )

    print("\n" + "=" * 72)
    print("POLICY VISUALIZATION")
    print("=" * 72)
    print(f"Action mode: {mode}")
    print(f"Training seed: {seed}")
    print(f"Model: {which}")
    print(f"Episodes: {episodes}")
    print(f"Video FPS: {fps}")
    print(f"Output: {video_path}")
    print("=" * 72 + "\n")

    env = make_env(
        action_mode=mode,
        seed=FINAL_EVAL_SEED_BASE,
        render_mode="rgb_array",
    )

    model = SAC.load(
        str(model_path),
        env=env,
    )

    writer = imageio.get_writer(
        str(video_path),
        fps=fps,
    )

    try:

        for episode in range(episodes):

            episode_seed = FINAL_EVAL_SEED_BASE + episode

            obs, info = env.reset(
                seed=episode_seed
            )

            terminated = False
            truncated = False

            total_reward = 0.0
            step = 0

            success = bool(
                info.get("is_success", False)
            )

            previous_ee = np.asarray(
                env.unwrapped.robot.get_ee_position(),
                dtype=float,
            ).copy()

            previous_object = np.asarray(
                obs["achieved_goal"],
                dtype=float,
            ).copy()

            ee_trajectory_length = 0.0
            object_trajectory_length = 0.0

            frame = env.render()

            if frame is not None:
                writer.append_data(frame)

            print("\n" + "-" * 72)
            print(
                f"Episode {episode + 1}/{episodes} "
                f"| seed={episode_seed}"
            )
            print("-" * 72)

            while not (terminated or truncated):

                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                total_reward += float(reward)
                step += 1

                success = success or bool(
                    info.get("is_success", False)
                )

                current_ee = np.asarray(
                    env.unwrapped.robot.get_ee_position(),
                    dtype=float,
                )

                current_object = np.asarray(
                    obs["achieved_goal"],
                    dtype=float,
                )

                ee_trajectory_length += float(
                    np.linalg.norm(
                        current_ee - previous_ee
                    )
                )

                object_trajectory_length += float(
                    np.linalg.norm(
                        current_object - previous_object
                    )
                )

                previous_ee = current_ee.copy()
                previous_object = current_object.copy()

                frame = env.render()

                if frame is not None:
                    writer.append_data(frame)

                if step == 1 or step % 5 == 0:
                    print(
                        f"step={step:02d} | "
                        f"action={np.round(action, 3)} | "
                        f"ee={np.round(current_ee, 3)} | "
                        f"object={np.round(current_object, 3)} | "
                        f"success={success}"
                    )

            final_error = float(
                np.linalg.norm(
                    np.asarray(
                        obs["achieved_goal"],
                        dtype=float,
                    )
                    - np.asarray(
                        obs["desired_goal"],
                        dtype=float,
                    )
                )
            )

            print()
            print(f"success: {success}")
            print(f"steps: {step}")
            print(f"reward: {total_reward:.3f}")
            print(
                f"EE trajectory: "
                f"{ee_trajectory_length:.4f} m"
            )
            print(
                f"Object trajectory: "
                f"{object_trajectory_length:.4f} m"
            )
            print(
                f"Final placement error: "
                f"{final_error:.4f} m"
            )

    finally:

        writer.close()
        env.close()

    print("\n" + "=" * 72)
    print("VIDEO CREATED")
    print("=" * 72)
    print(video_path)
    print("=" * 72)


# ===
# Run
# ===
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Record a trained SAC robot policy."
    )

    parser.add_argument(
        "--mode",
        choices=ACTION_MODES,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--model",
        choices=("best", "final"),
        default="final",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=12,
        help="Playback speed of the generated video.",
    )

    args = parser.parse_args()

    main(
        mode=args.mode,
        seed=args.seed,
        episodes=args.episodes,
        which=args.model,
        fps=args.fps,
    )