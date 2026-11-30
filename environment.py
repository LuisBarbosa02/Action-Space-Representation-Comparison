"""
Experiments environment. Here, the robot, task, reward, observation information,
training, and algorithm remains the same. Only action space representation changes.
"""

from __future__ import annotations

from typing import Dict

import gymnasium as gym
import numpy as np
import panda_gym # Loads Panda-Gym environments into Gymnasium
from gymnasium import spaces

from config import (
    ADD_JOINT_STATE_TO_OBSERVATION,
    ENV_IDS,
    MAX_RESET_ATTEMPTS,
    REJECT_INITIAL_SUCCESS,
    TRAIN_RENDER_MODE,
)

# ==========================
# Change Default Environment
# ==========================
class RejectInitiallySolvedEpisode(gym.Wrapper):
    """
    Rejects initial states that already starts as successful.

    Some episodes may start within the 5 cm success threshold, producing a
    one-step success without the robot learning the pick-and-place task.
    """

    def __init__(self, env: gym.Env, max_attempts: int = 100):
        super().__init__(env)
        self.max_attempts = int(max_attempts)

    @staticmethod
    def _is_success(info) -> bool:
        value = info.get("is_success", False)
        return bool(np.asarray(value).item())

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        attempts = 1

        while self._is_success(info):
            if attempts >= self.max_attempts:
                raise RuntimeError(
                    f"Could not sample a non-successful initial state after {self.max_attempts} reset attempts."
                )
            
            obs, info = self.env.reset(seed=None, options=options)
            attempts += 1

        return obs, info


class AddPandaJointState(gym.ObservationWrapper):
    """
    Adds 7 joint positions and 7 joint velocities to the observation state.

    By default, the observation contains end-effector position,
    end-effector velocity and finger opening, but not the arm joint state.

    For a fair joint vs cartesian space comparison, both action spaces receive
    the same additional joint position (q) and joint velocity (q_dot) information.
    """

    # Number of joints (DoF) in the robot
    N_ARM_JOINTS = 7

    def __init__(self, env: gym.Env):
        super().__init__(env)

        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("Expected Panda-Gym Dict observation space.")

        old_obs_space = env.observation_space["observation"]
        extra_dim = 2 * self.N_ARM_JOINTS

        low = np.concatenate(
            [
                np.asarray(old_obs_space.low, dtype=np.float32),
                np.full(extra_dim, -np.inf, dtype=np.float32),
            ]
        )
        high = np.concatenate(
            [
                np.asarray(old_obs_space.high, dtype=np.float32),
                np.full(extra_dim, np.inf, dtype=np.float32),
            ]
        )

        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(low=low, high=high, dtype=np.float32),
                "achieved_goal": env.observation_space["achieved_goal"],
                "desired_goal": env.observation_space["desired_goal"],
            }
        )

    def _joint_state(self) -> np.ndarray:
        robot = self.env.unwrapped.robot
        arm_joint_indices = np.asarray(robot.joint_indices[: self.N_ARM_JOINTS], dtype=int)

        q = np.array(
            [robot.get_joint_angle(int(j)) for j in arm_joint_indices], dtype=np.float32,
        )
        q_dot = np.array(
            [robot.get_joint_velocity(int(j)) for j in arm_joint_indices], dtype=np.float32,
        )

        return np.concatenate([q, q_dot]).astype(np.float32)

    def observation(self, observation: Dict[str, np.ndarray]):
        observation = {
            key: np.asarray(value, dtype=np.float32).copy()
            for key, value in observation.items()
        }
        observation["observation"] = np.concatenate(
            [observation["observation"], self._joint_state()]
        ).astype(np.float32)
        return observation


# ===========
# Environment
# ===========
def make_env(
    action_mode: str,
    seed: int = 42,
    render_mode: str = TRAIN_RENDER_MODE,
    add_joint_state: bool = ADD_JOINT_STATE_TO_OBSERVATION,
    reject_initial_success: bool = REJECT_INITIAL_SUCCESS,
) -> gym.Env:
    """
    Create environment.
    """

    action_mode = action_mode.lower().strip()
    if action_mode not in ENV_IDS:
        raise ValueError(
            f"Unknown action_mode={action_mode!r}. Use one of: {tuple(ENV_IDS.keys())}."
        )

    if render_mode not in {"rgb_array", "human"}:
        raise ValueError(
            "Choose between 'rgb_array' or 'human' render_mode."
        )

    env = gym.make(ENV_IDS[action_mode], render_mode=render_mode)

    if reject_initial_success:
        env = RejectInitiallySolvedEpisode(env, max_attempts=MAX_RESET_ATTEMPTS)

    if add_joint_state:
        env = AddPandaJointState(env)

    # Initialize RNGs once at construction.
    env.reset(seed=seed)
    env.action_space.seed(seed)

    return env


# ----------------
# Helper functions
# ----------------
def action_description(action_mode: str) -> str:
    action_mode = action_mode.lower().strip()
    if action_mode == "cartesian":
        return "[dx, dy, dz, gripper]"
    if action_mode == "joint":
        return "[dq1, dq2, dq3, dq4, dq5, dq6, dq7, gripper]"
    raise ValueError(action_mode)


def print_environment_information(env: gym.Env, action_mode: str) -> None:
    base = env.unwrapped
    print("\n" + "=" * 72)
    print(f"ACTION REPRESENTATION: {action_mode.upper()}")
    print("=" * 72)
    print(f"Environment ID: {ENV_IDS[action_mode]}")
    print(f"Action space: {env.action_space}")
    print(f"Action-space shape: {env.action_space.shape}")
    print(f"Action interpretation: {action_description(action_mode)}")
    print(f"Observation space: {env.observation_space}")
    print(f"Reward type: {base.task.reward_type}")
    print(f"Success distance threshold: {base.task.distance_threshold:.3f} m")
    print(f"Reject initially-solved episodes: {REJECT_INITIAL_SUCCESS}")
    print(f"Physics/control step dt: {base.sim.dt:.4f} s")
    print("=" * 72 + "\n")