"""
End-effector movement assessment.
"""

import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np
from config import ENV_IDS, FINAL_EVAL_SEED_BASE
from environment import make_env

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'movement_assessment'
MODES = ('cartesian', 'joint')
# Fixed, evenly spaced subset of the original 500 evaluation scenario seeds.
SCENARIO_SEEDS = [FINAL_EVAL_SEED_BASE + 25 * i for i in range(20)]
HORIZON = 50
CART_SCALE = 0.05   # m per axis per step
JOINT_SCALE = 0.05  # rad per joint per step
CLEARANCE = 0.10   # m above initial object and target
TOLERANCE = 0.02   # m from each waypoint, not the task success threshold


def ee_position(robot):
    return np.asarray(robot.get_ee_position(), dtype=float)


def joint_angles(robot):
    return np.asarray([robot.get_joint_angle(int(j))
                       for j in robot.joint_indices[:7]], dtype=float)


def norm(x):
    return float(np.linalg.norm(x))


def make_action(robot, mode, target):
    # Identical Cartesian intermediate command for both scripted controllers.
    cart = np.clip((target - ee_position(robot)) / CART_SCALE, -1.0, 1.0)
    # Panda-Gym 3.0.7 uses this function for Cartesian arm actions.
    # It applies its native 5 cm scaling, height clipping and IK orientation.
    # Copy the input to avoid in-place mutation by library code.
    q_ref = np.asarray(robot.ee_displacement_to_target_arm_angles(cart.copy()), dtype=float)
    q_delta = q_ref - joint_angles(robot)
    demand = float(np.max(np.abs(q_delta)))
    limited = demand > JOINT_SCALE + 1e-9
    if mode == 'cartesian':
        arm = cart
    else:
        # IK is used only to generate a scripted reference, not to move the robot.
        # The native joint-space interface still limits each command to 0.05 rad.
        arm = np.clip(q_delta / JOINT_SCALE, -1.0, 1.0)
    # Zero gripper command requests no change in finger width. No grasping.
    return np.r_[arm, 0.0].astype(np.float32), demand, limited


def run_scenario(env, mode, scenario_seed, obs, waypoints):
    robot = env.unwrapped.robot
    start = ee_position(robot)
    previous = start.copy()
    reached = 0
    steps = 0
    reached_at = [None, None]
    path = 0.0
    reference_limited_steps = 0
    largest_reference_increment = 0.0
    terminated = truncated = False
    trace = []

    def check_waypoints():
        nonlocal reached
        while reached < len(waypoints) and norm(ee_position(robot) - waypoints[reached]) <= TOLERANCE:
            reached_at[reached] = steps
            reached += 1

    check_waypoints()
    while reached < len(waypoints) and steps < HORIZON and not (terminated or truncated):
        target = waypoints[reached]
        waypoint_number = reached + 1
        action, demand, limited = make_action(robot, mode, target)
        reference_limited_steps += int(limited)
        largest_reference_increment = max(largest_reference_increment, demand)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        current = ee_position(robot)
        movement = norm(current - previous)
        path += movement
        previous = current
        trace.append({
            'scenario_seed': scenario_seed, 'action_mode': mode, 'step': steps,
            'waypoint': waypoint_number, 'waypoint_error_m': norm(current - target),
            'ee_displacement_m': movement, 'max_ik_joint_increment_rad': demand,
            'ik_reference_exceeds_joint_scale': int(limited),
        })
        check_waypoints()

    if reached == 2:
        status = 'both_waypoints_reached'
    elif terminated:
        status = 'task_terminated_before_waypoints'
    elif truncated and steps < HORIZON:
        status = 'early_truncation'
    else:
        status = '50_step_limit'
    row = {
        'scenario_seed': scenario_seed, 'action_mode': mode,
        'initial_distance_to_waypoint_1_m': norm(start - waypoints[0]),
        'distance_between_waypoints_m': norm(waypoints[1] - waypoints[0]),
        'waypoints_reached': reached, 'both_waypoints_reached': int(reached == 2),
        'steps_to_waypoint_1': reached_at[0], 'steps_to_waypoint_2': reached_at[1],
        'steps_executed': steps, 'status': status,
        'final_waypoint_error_m': norm(ee_position(robot) - waypoints[1]),
        'active_waypoint_error_m': norm(ee_position(robot) - waypoints[min(reached, 1)]),
        'ee_path_m': path, 'ik_reference_exceeds_joint_scale_steps': reference_limited_steps,
        'max_ik_joint_increment_rad': largest_reference_increment,
        'task_terminated': int(terminated), 'task_truncated': int(truncated),
    }
    # Save exact waypoint coordinates for reproducibility.
    for i, point in enumerate(waypoints, 1):
        for axis, value in zip('xyz', point):
            row[f'waypoint_{i}_{axis}_m'] = float(value)
    return row, trace


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if version('panda-gym') != '3.0.7':
        raise RuntimeError('Run with the thesis version of Panda-Gym (3.0.7).')
    expected = {'cartesian': 'PandaPickAndPlace-v3', 'joint': 'PandaPickAndPlaceJoints-v3'}
    if any(ENV_IDS[m] != expected[m] for m in MODES):
        raise RuntimeError('The active configuration does not match the thesis environments.')
    envs = {}
    rows, traces = [], []
    try:
        for mode in MODES:
            env = make_env(mode, seed=SCENARIO_SEEDS[0], render_mode='rgb_array',
                           add_joint_state=True, reject_initial_success=True)
            envs[mode] = env
            if env.spec.max_episode_steps != HORIZON or not np.isclose(env.unwrapped.sim.dt, 0.04):
                raise RuntimeError('The episode limit or simulation timestep does not match the thesis.')
        for seed in SCENARIO_SEEDS:
            # Verify matching initial observation (including q, q_dot and goals).
            # Fail loudly rather than comparing unmatched scenarios.
            obs = {mode: envs[mode].reset(seed=seed)[0] for mode in MODES}
            for key in ('observation', 'achieved_goal', 'desired_goal'):
                if not np.allclose(obs['cartesian'][key], obs['joint'][key], rtol=0, atol=1e-6):
                    raise RuntimeError(f'Initial states do not match: seed={seed}, key={key}')
            waypoints = [np.asarray(obs['cartesian'][key], dtype=float) + np.array([0., 0., CLEARANCE])
                         for key in ('achieved_goal', 'desired_goal')]
            for mode in MODES:
                row, trace = run_scenario(envs[mode], mode, seed, obs[mode], waypoints)
                rows.append(row)
                traces.extend(trace)
                print(seed, mode, row['status'], row['steps_executed'])
    finally:
        for env in envs.values():
            env.close()

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv('scripted_movement_scenarios.csv', rows)
    write_csv('scripted_movement_steps.csv', traces)
    summaries = []
    # Descriptive results only. For completion-time comparison, use the common
    # subset of scenarios completed by both interfaces, not different subsets.
    completed_by = {m: {r['scenario_seed'] for r in rows if r['action_mode'] == m and r['both_waypoints_reached']}
                    for m in MODES}
    common = completed_by['cartesian'] & completed_by['joint']
    for mode in MODES:
        group = [r for r in rows if r['action_mode'] == mode]
        matched = [r for r in group if r['scenario_seed'] in common]
        steps_total = sum(r['steps_executed'] for r in group)
        summaries.append({
            'action_mode': mode, 'scenarios': len(group),
            'both_waypoints_reached': len(completed_by[mode]),
            'completed_by_both': len(common),
            'mean_steps_common_completed_scenarios': float(np.mean([r['steps_executed'] for r in matched])) if matched else '',
            'mean_final_waypoint_error_m': float(np.mean([r['final_waypoint_error_m'] for r in group])),
            'reference_exceeds_joint_scale_steps': sum(r['ik_reference_exceeds_joint_scale_steps'] for r in group),
            'total_executed_steps': steps_total,
            'pct_steps_reference_exceeds_joint_scale': 100 * sum(r['ik_reference_exceeds_joint_scale_steps'] for r in group) / steps_total if steps_total else '',
            'early_task_terminations': sum(r['status'] == 'task_terminated_before_waypoints' for r in group),
        })
    write_csv('scripted_movement_summary.csv', summaries)
    for row in summaries:
        print(row)
    print(f'Saved results in {OUT}')


if __name__ == '__main__':
    main()