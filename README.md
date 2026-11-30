# Action-Space Comparison for Robotic Pick-and-Place

## Context

This project contains the experiments for the bachelor thesis *Evaluating Action-Space Representations for Deep Reinforcement Learning in Autonomous Robotic Pick-and-Place*. It compares two built-in Panda-Gym control interfaces for the same Franka Emika Panda pick-and-place task:

- **Cartesian control:** `PandaPickAndPlace-v3` — 4 actions (`dx, dy, dz, gripper`).
- **Joint-space control:** `PandaPickAndPlaceJoints-v3` — 8 actions (`dq1, ..., dq7, gripper`).

Both methods use Soft Actor-Critic (SAC) with Hindsight Experience Replay (HER).

## How to Use

### Installation

The experiment used **Python 3.10.21** and the following main package versions:

| Package | Version |
| --- | --- |
| Gymnasium | 1.4.0 |
| Panda-Gym | 3.0.7 |
| PyBullet | 3.2.7 |
| Stable-Baselines3 | 2.9.0 |
| PyTorch | 2.14.1 |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |

The project also uses TensorBoard and Matplotlib.

From the project directory, create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

**Hardware:** `config.py` sets `DEVICE = "cuda"`, so the supplied configuration expects a CUDA-capable NVIDIA GPU. The experiments were run with an NVIDIA GeForce RTX 3050 Laptop GPU. To run without CUDA, change the device setting in `config.py` to `"cpu"`.

### Running the Project

Run the following commands from the directory containing the Python scripts.

**1. Train all policies**

```bash
python run_experiments.py
```

This trains Cartesian and joint-space control using seeds `42`, `123`, `456`, `789`, and `1001`: **10 runs**, with **1,000,000 environment steps per run**. During training, each policy is evaluated on 100 deterministic episodes every 10,000 steps. Existing `final_model.zip` files are skipped unless `--overwrite` is specified.

**2. Evaluate the final policies**

```bash
python evaluate.py --all --model final
```

Each final policy is evaluated on **500 deterministic episodes**. The thesis compares the final fixed-budget models, not the best intermediate checkpoints.

**3. Aggregate results across seeds**

```bash
python aggregate_results.py
```

**4. Calculate statistical and per-seed comparisons**

```bash
python statistical_analysis.py
```

**5. Generate figures**

```bash
python plot_results.py
```

**6. Analyze successful episodes and assess movement capabilities**
```bash
python analyze_successful_episodes.py
python assess_movement.py
```

**7. Thesis tables**
```bash
python export_thesis_tables.py --configuration
```

### Files and Results

The main scripts are:

- `config.py` — environments, seeds, hyperparameters, evaluation settings, and output paths.
- `environment.py` — creates the built-in environments and applies the two shared wrappers.
- `train.py`, `run_experiments.py`, `callbacks.py` — train policies and record periodic evaluations.
- `evaluate.py`, `metrics.py` — evaluate final policies and save episode-level metrics.
- `aggregate_results.py`, `statistical_analysis.py`, `plot_results.py` — summarize and analyze results.
- `analyze_successful_episodes.py`, `assess_movement.py` — perform the supplementary movement analyses.
- `export_thesis_tables.py` — export thesis tables and supporting numerical results.

Generated files are stored under `outputs/`, including:

```text
outputs/
├── models/<action_mode>/seed_<seed>/final_model.zip
├── results/<action_mode>/seed_<seed>_learning_curve.csv
├── results/<action_mode>/seed_<seed>_final_episodes.csv
├── results/<action_mode>/seed_<seed>_final_summary.csv
├── results/aggregate_final_results.csv
├── results/per_seed_final_comparison.csv
├── results/paired_statistical_comparison.csv
├── results/welch_statistical_comparison.csv
├── results/leave_one_seed_pair_out.csv
├── results/steps_to_success_threshold.csv
├── results/learning_success_rate_across_seeds.csv
├── movement_assessment/
├── thesis_tables/
└── plots/
```

**Reproducibility note:** The supplied `statistical_analysis.py` computes unpaired Welch confidence intervals as the primary analysis, paired confidence intervals as a sensitivity check, and leave-one-seed-pair-out comparisons of final success. When using the saved experimental results, steps 1 and 2 and the `assess_movement.py` command can be skipped.