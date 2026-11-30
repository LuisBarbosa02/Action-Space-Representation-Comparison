"""
Export thesis tables and supporting numerical results from existing CSVs.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from config import (ACTION_MODES, SEEDS, RESULTS_DIR, OUTPUT_DIR, SUCCESS_THRESHOLD,
                    TOTAL_TIMESTEPS, N_FINAL_EVAL_EPISODES, EVAL_FREQ,
                    N_EVAL_EPISODES, SAC_KWARGS, HER_KWARGS)

OUT = OUTPUT_DIR / "thesis_tables"
MOVEMENT = OUTPUT_DIR / "movement_assessment"


def read(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote: {OUT / name}")


def by_key(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate values of {key}")
    return result


def verify_episode_summaries():
    """Confirm that the saved policy summaries match their episode records."""
    fields = {
        "success_rate": "success", "mean_reward": "reward",
        "mean_episode_steps": "steps", "mean_simulated_time_s": "simulated_time_s",
        "mean_final_placement_error_m": "final_placement_error_m",
        "mean_ee_trajectory_length_m": "ee_trajectory_length_m",
        "mean_object_trajectory_length_m": "object_trajectory_length_m",
        "mean_success_steps": "steps", "mean_success_time_s": "simulated_time_s",
        "mean_success_ee_trajectory_length_m": "ee_trajectory_length_m",
        "mean_success_object_trajectory_length_m": "object_trajectory_length_m",
    }
    for mode in ACTION_MODES:
        for seed in SEEDS:
            path = RESULTS_DIR / mode
            episodes = read(path / f"seed_{seed}_final_episodes.csv")
            summary, = read(path / f"seed_{seed}_final_summary.csv")
            if len(episodes) != N_FINAL_EVAL_EPISODES or float(summary["n_episodes"]) != len(episodes):
                raise ValueError(f"Unexpected episode count: {mode}, {seed}")
            if summary["action_mode"] != mode or int(summary["training_seed"]) != seed or summary["model"] != "final":
                raise ValueError(f"Wrong policy summary: {mode}, {seed}")
            if any(float(r["success"]) not in (0, 1) for r in episodes):
                raise ValueError(f"Invalid success values: {mode}, {seed}")
            successful = [r for r in episodes if float(r["success"]) == 1]
            for key, field in fields.items():
                subset = successful if key.startswith("mean_success_") else episodes
                value = mean(float(r[field]) for r in subset) if subset else math.nan
                expected = float(summary[key])
                if not (math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
                        or (math.isnan(value) and math.isnan(expected))):
                    raise ValueError(f"Episode/summary mismatch: {mode}, {seed}, {key}")


def export_results():
    verify_episode_summaries()
    per_seed = by_key(read(RESULTS_DIR / "per_seed_final_comparison.csv"), "seed")
    aggregate = by_key(read(RESULTS_DIR / "aggregate_final_results.csv"), "action_mode")
    paired = by_key(read(RESULTS_DIR / "paired_statistical_comparison.csv"), "metric")
    welch = by_key(read(RESULTS_DIR / "welch_statistical_comparison.csv"), "metric")
    threshold_rows = read(RESULTS_DIR / "steps_to_success_threshold.csv")
    threshold = {(r["action_mode"], int(r["seed"])): r for r in threshold_rows}
    write("table_3_per_seed.csv", [
        {"seed": seed,
         "cartesian_success_pct": 100 * float(per_seed[str(seed)]["cartesian_success_rate"]),
         "joint_success_pct": 100 * float(per_seed[str(seed)]["joint_success_rate"]),
         "difference_pp": 100 * float(per_seed[str(seed)]["difference_success_rate"]),
         "cartesian_auc": float(per_seed[str(seed)]["cartesian_success_auc"]),
         "joint_auc": float(per_seed[str(seed)]["joint_success_auc"])} for seed in SEEDS])
    def threshold_value(mode, seed):
        value = float(threshold[(mode, seed)]["first_timesteps_at_threshold"])
        return int(value) if math.isfinite(value) else "Not reached"
    write("table_4_threshold.csv", [{"seed": seed,
        "cartesian_steps": threshold_value("cartesian", seed),
        "joint_steps": threshold_value("joint", seed)} for seed in SEEDS])

    table5 = []
    for label, metric, scale in [("Final success (%)", "success_rate", 100),
            ("Final placement error (cm)", "mean_final_placement_error_m", 100),
            ("Sparse return", "mean_reward", 1), ("Episode steps (all episodes)", "mean_episode_steps", 1),
            ("Normalized learning AUC", "success_auc", 1)]:
        row = {"metric": label}
        for mode in ACTION_MODES:
            if metric == "success_auc":
                avg, sd = welch[metric][f"{mode}_mean"], welch[metric][f"{mode}_sd"]
            else:
                avg = aggregate[mode][f"{metric}_mean_across_seeds"]
                sd = aggregate[mode][f"{metric}_std_across_seeds"]
            row[f"{mode}_mean"] = float(avg) * scale
            row[f"{mode}_sample_sd"] = float(sd) * scale
        table5.append(row)
    # The last row is a count, not a mean or SD.
    table5.append({"metric": f"Runs reaching {SUCCESS_THRESHOLD:.0%} success",
        "cartesian_mean": f"{aggregate['cartesian']['seeds_reaching_threshold']} / {len(SEEDS)}",
        "cartesian_sample_sd": "", "joint_mean": f"{aggregate['joint']['seeds_reaching_threshold']} / {len(SEEDS)}",
        "joint_sample_sd": ""})
    write("table_5_outcomes.csv", table5)

    write("table_6_execution_efficiency.csv", [
        {"measure": label, "cartesian_mean": float(welch[m]["cartesian_mean"]),
         "joint_mean": float(welch[m]["joint_mean"]),
         "welch_ci_low": float(welch[m]["difference_95_ci_low"]),
         "welch_ci_high": float(welch[m]["difference_95_ci_high"]),
         "paired_ci_low": float(paired[m]["difference_95_ci_low"]),
         "paired_ci_high": float(paired[m]["difference_95_ci_high"])}
        for label, m in [("Completion steps", "mean_success_steps"),
                         ("Simulated completion time (s)", "mean_success_time_s"),
                         ("End-effector path length (m)", "mean_success_ee_trajectory_length_m"),
                         ("Object path length (m)", "mean_success_object_trajectory_length_m")]])

    # Export all seven differences in the units used by the thesis.
    inference = []
    for m, w in welch.items():
        p = paired[m]
        scale = 100 if m in ("success_rate", "mean_final_placement_error_m") else 1
        unit = "percentage points" if m == "success_rate" else "cm" if m == "mean_final_placement_error_m" else "steps" if m == "mean_success_steps" else "s" if m == "mean_success_time_s" else "m" if "length_m" in m else "normalized AUC"
        inference.append({"metric": m, "difference_unit": unit,
            "mean_difference": float(w["mean_difference_cartesian_minus_joint"]) * scale,
            "welch_ci_low": float(w["difference_95_ci_low"]) * scale,
            "welch_ci_high": float(w["difference_95_ci_high"]) * scale,
            "welch_degrees_of_freedom": float(w["degrees_of_freedom"]),
            "paired_ci_low": float(p["difference_95_ci_low"]) * scale,
            "paired_ci_high": float(p["difference_95_ci_high"]) * scale,
            "paired_cohens_dz": float(p["cohens_dz"])})
    write("statistical_results_thesis_units.csv", inference)

    # All plot data and descriptive statistics cited in the text.
    write("figure_2_3_per_seed.csv", [{"seed": seed,
        **{f"{mode}_success_pct": 100 * float(per_seed[str(seed)][f"{mode}_success_rate"]) for mode in ACTION_MODES},
        **{f"{mode}_placement_error_cm": 100 * float(per_seed[str(seed)][f"{mode}_mean_final_placement_error_m"]) for mode in ACTION_MODES}} for seed in SEEDS])
    curves = read(RESULTS_DIR / "learning_success_rate_across_seeds.csv")
    write("learning_checkpoint_statistics.csv", [
        {"action_mode": r["action_mode"], "timesteps": int(r["timesteps"]),
         **{k + "_pct": 100 * float(r[k]) for k in ("mean_success_rate", "sample_sd", "min_success_rate", "max_success_rate")}}
        for r in curves])
    threshold_summary = []
    for mode in ACTION_MODES:
        group = sorted((r for r in curves if r["action_mode"] == mode), key=lambda r: int(r["timesteps"]))
        crossing = next((int(r["timesteps"]) for r in group if float(r["mean_success_rate"]) >= SUCCESS_THRESHOLD), None)
        threshold_summary.append({"action_mode": mode,
            "mean_curve_first_threshold_step": crossing if crossing is not None else "Not reached",
            "individual_runs_reaching_threshold": aggregate[mode]["seeds_reaching_threshold"],
            "mean_steps_among_reaching_runs": aggregate[mode]["steps_to_threshold_mean"],
            "sample_sd_steps_among_reaching_runs": aggregate[mode]["steps_to_threshold_std"]})
    write("threshold_summary.csv", threshold_summary)
    loo = read(RESULTS_DIR / "leave_one_seed_pair_out.csv")
    write("leave_one_pair_out_pp.csv", [{"excluded_seed": int(r["excluded_seed"]),
        "mean_difference_pp": float(r["mean_difference_cartesian_minus_joint"]) * 100} for r in loo])

    loo_pp = [100 * float(r["mean_difference_cartesian_minus_joint"]) for r in loo]
    write("leave_one_pair_out_range.csv", [{"minimum_mean_difference_pp": min(loo_pp),
        "maximum_mean_difference_pp": max(loo_pp)}])

    # Existing episode analysis and movement scenario results. Do not rerun physics.
    write("successful_episodes_overall.csv", read(MOVEMENT / "successful_episodes_overall.csv"))
    write("successful_episodes_per_seed.csv", read(MOVEMENT / "successful_episodes_per_seed.csv"))
    scenarios = read(MOVEMENT / "scripted_movement_scenarios.csv")
    saved = by_key(read(MOVEMENT / "scripted_movement_summary.csv"), "action_mode")
    completed = {m: {r["scenario_seed"] for r in scenarios if r["action_mode"] == m and int(r["both_waypoints_reached"])} for m in ACTION_MODES}
    common = set.intersection(*completed.values())
    movement = []
    for mode in ACTION_MODES:
        group = [r for r in scenarios if r["action_mode"] == mode]
        matched = [r for r in group if r["scenario_seed"] in common]
        steps = [int(r["steps_executed"]) for r in matched]
        total = sum(int(r["steps_executed"]) for r in group)
        clipped = sum(int(r["ik_reference_exceeds_joint_scale_steps"]) for r in group)
        row = {"action_mode": mode, "scenarios": len(group),
               "both_waypoints_reached": len(completed[mode]), "completed_by_both": len(common),
               "mean_steps_common_completed_scenarios": mean(steps) if steps else math.nan,
               "max_steps_common_completed_scenarios": max(steps) if steps else "",
               "reference_exceeds_joint_scale_steps": clipped, "total_executed_steps": total,
               "pct_steps_reference_exceeds_joint_scale": 100 * clipped / total if total else math.nan}
        for k in row:
            if k not in ("action_mode", "max_steps_common_completed_scenarios") and not math.isclose(float(row[k]), float(saved[mode][k]), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Movement scenario/summary mismatch: {mode}, {k}")
        movement.append(row)
    write("scripted_movement_summary.csv", movement)


def export_configuration():
    """Inspect the actual wrapped environments and SB3 policy defaults.

    Component names and grouping follow the Panda-Gym observation schema;
    runtime checks verify the dimensions. No model training is performed.
    """
    import inspect
    import numpy as np
    from environment import make_env, AddPandaJointState
    from stable_baselines3.sac.policies import MultiInputPolicy
    from config import ADD_JOINT_STATE_TO_OBSERVATION

    robot_components = [("End-effector position", 3), ("End-effector velocity", 3), ("Gripper opening", 1)]
    task_components = [("Object position", 3), ("Object orientation", 3), ("Object linear velocity", 3), ("Object angular velocity", 3)]
    components = None
    episode_length = None
    bounds = None
    for mode in ACTION_MODES:
        env = make_env(mode, seed=SEEDS[0])
        try:
            obs, _ = env.reset(seed=SEEDS[0])
            if len(env.unwrapped.robot.get_obs()) != sum(v for _, v in robot_components) or len(env.unwrapped.task.get_obs()) != sum(v for _, v in task_components):
                raise ValueError("Unexpected Panda-Gym observation schema")
            arm_joints = AddPandaJointState.N_ARM_JOINTS if ADD_JOINT_STATE_TO_OBSERVATION else 0
            group = robot_components + task_components + [("Arm joint positions", arm_joints), ("Arm joint velocities", arm_joints)]
            general, achieved, desired = (int(np.size(obs[k])) for k in ("observation", "achieved_goal", "desired_goal"))
            if general != sum(v for _, v in group):
                raise ValueError("Unexpected wrapped observation size")
            current = group + [("General observation", general), ("Achieved goal", achieved), ("Desired goal", desired), ("Total observation", general + achieved + desired)]
            current_bounds = (float(np.min(env.action_space.low)), float(np.max(env.action_space.high)))
            if components is not None and (current != components or env.spec.max_episode_steps != episode_length or current_bounds != bounds):
                raise ValueError("Control methods do not share the expected configuration")
            components, episode_length, bounds = current, env.spec.max_episode_steps, current_bounds
        finally:
            env.close()
    write("table_1_observation_components.csv", [{"component": k, "size": v} for k, v in components])
    kw = SAC_KWARGS["policy_kwargs"]
    arch = kw["net_arch"]
    signature = inspect.signature(MultiInputPolicy.__init__).parameters
    activation = kw.get("activation_fn", signature["activation_fn"].default).__name__
    optimizer = kw.get("optimizer_class", signature["optimizer_class"].default).__name__
    ent = SAC_KWARGS["ent_coef"]
    ent_text = f"Automatic, initial {ent.split('_', 1)[1]}" if isinstance(ent, str) and ent.startswith("auto_") else str(ent)
    hyperparameters = [
        ("Algorithm", "SAC + HER", "train.py"), ("Network type", "MLP", "train.py: MultiInputPolicy / vector observations"),
        ("Network architecture (actor and critic)", str(arch), "config.SAC_KWARGS"),
        ("Activation function", activation, "SB3 policy default / override"), ("Optimizer", optimizer, "SB3 policy default / override"),
        ("Learning rate", SAC_KWARGS["learning_rate"], "config.SAC_KWARGS"), ("Discount factor", SAC_KWARGS["gamma"], "config.SAC_KWARGS"),
        ("Target-network update (tau)", SAC_KWARGS["tau"], "config.SAC_KWARGS"), ("Batch size", SAC_KWARGS["batch_size"], "config.SAC_KWARGS"),
        ("Replay buffer", SAC_KWARGS["buffer_size"], "config.SAC_KWARGS"), ("HER strategy", HER_KWARGS["goal_selection_strategy"], "config.HER_KWARGS"),
        ("HER sampled goals (k)", HER_KWARGS["n_sampled_goal"], "config.HER_KWARGS"), ("Number of critics", kw["n_critics"], "config.SAC_KWARGS"),
        ("Entropy coefficient", ent_text, "config.SAC_KWARGS"), ("Observation clipping", "None", "train.py/environment.py: no clipping wrapper"),
        ("Action clipping", str(list(bounds)), "environment action bounds"), ("Episode length", episode_length, "environment spec"),
        ("Learning starts", SAC_KWARGS["learning_starts"], "config.SAC_KWARGS"), ("Testing", EVAL_FREQ, "config.EVAL_FREQ"),
        ("Number of testing episodes", N_EVAL_EPISODES, "config.N_EVAL_EPISODES")]
    write("table_2_hyperparameters.csv", [{"hyperparameter": k, "value": v, "source": src} for k, v, src in hyperparameters])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", action="store_true", help="Also export Tables 1–2 (requires original simulator and SB3 dependencies).")
    args = parser.parse_args()
    export_results()
    if args.configuration:
        export_configuration()
