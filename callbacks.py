"""
Callback used in training.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from metrics import append_dict_row_csv, evaluate_model


# ========
# Callback
# ========
class FixedSeedEvaluationCallback(BaseCallback):
    """
    Evaluate at fixed intervals on the same deterministic episode seeds.
    Best model is selected first by success rate and secondly by mean reward.
    """

    def __init__(
        self,
        eval_env,
        eval_freq: int,
        n_eval_episodes: int,
        seed_base: int,
        log_path: Path,
        best_model_path: Path,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.seed_base = int(seed_base)
        self.log_path = Path(log_path)
        self.best_model_path = Path(best_model_path)

        self.best_success = -1.0
        self.best_reward = float("-inf")
        self.next_eval = self.eval_freq

    def _evaluate_and_log(self, timestep: int, allow_best_save: bool = True) -> None:
        summary, _ = evaluate_model(
            model=self.model,
            env=self.eval_env,
            n_episodes=self.n_eval_episodes,
            seed_base=self.seed_base,
            deterministic=True,
        )

        row = {"timesteps": int(timestep), **summary}
        append_dict_row_csv(self.log_path, row)

        success = float(summary["success_rate"])
        reward = float(summary["mean_reward"])

        if self.verbose:
            print(
                f"[evaluation] steps={timestep:,} success={success:.3f} mean_reward={reward:.3f}"
            )

        is_better = (success > self.best_success) or (
            success == self.best_success and reward > self.best_reward
        )

        if allow_best_save and is_better:
            self.best_success = success
            self.best_reward = reward
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_model_path))

    def _on_training_start(self) -> None:
        self._evaluate_and_log(timestep=0, allow_best_save=False)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate_and_log(timestep=self.num_timesteps)
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        self.eval_env.close()