"""
Descriptive analysis of existing final evaluations
"""

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'outputs' / 'results'
OUT = ROOT / 'outputs' / 'movement_assessment'
SEEDS = (42, 123, 456, 789, 1001)
MODES = ('cartesian', 'joint')


def summarize(steps, total):
    steps = np.asarray(steps, dtype=float)
    if len(steps) == 0:
        raise ValueError('No successful episodes in the selected data.')
    return {
        'evaluated_episodes': total,
        'successful_episodes': len(steps),
        'mean_steps': float(steps.mean()),
        'median_steps': float(np.median(steps)),
        'min_steps': int(steps.min()),
        'max_steps': int(steps.max()),
        'success_within_25': int(np.sum(steps <= 25)),
        'pct_success_within_25': float(100 * np.mean(steps <= 25)),
        'success_40_to_50': int(np.sum(steps >= 40)),
        'success_at_50': int(np.sum(steps == 50)),
    }


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    per_seed, overall = [], []
    for mode in MODES:
        pooled, policy_means = [], []
        total = 0
        for seed in SEEDS:
            path = RESULTS / mode / f'seed_{seed}_final_episodes.csv'
            with path.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 500:
                raise ValueError(f'{path}: expected 500 final episodes, got {len(rows)}')
            success = np.array([float(r['success']) for r in rows])
            steps = np.array([float(r['steps']) for r in rows])
            if not np.all(np.isin(success, [0, 1])) or not np.all((steps >= 1) & (steps <= 50) & (steps == np.floor(steps))):
                raise ValueError(f'{path}: invalid episode data')
            successful = steps[success == 1]
            stats = summarize(successful, len(rows))
            per_seed.append({'action_mode': mode, 'training_seed': seed, **stats})
            pooled.extend(successful)
            policy_means.append(stats['mean_steps'])
            total += len(rows)
        stats = summarize(pooled, total)
        stats['pooled_mean_steps'] = stats.pop('mean_steps')
        stats['mean_steps_across_policies'] = float(np.mean(policy_means))
        overall.append({'action_mode': mode, **stats})
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'successful_episodes_per_seed.csv', per_seed)
    write_csv(OUT / 'successful_episodes_overall.csv', overall)
    for row in overall:
        print(row)
    print(f'Saved results in {OUT}')


if __name__ == '__main__':
    main()