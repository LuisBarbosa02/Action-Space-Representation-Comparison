"""
Central configuration file for the project.
"""

from pathlib import Path

# -----------
# Experiments
# -----------
ACTION_MODES = ("cartesian", "joint")
SEEDS = (42, 123, 456, 789, 1001)

# -----------
# Environment
# -----------
ENV_IDS = {
    "cartesian": "PandaPickAndPlace-v3",
    "joint": "PandaPickAndPlaceJoints-v3",
}

TRAIN_RENDER_MODE = "rgb_array"
VISUAL_RENDER_MODE = "human"

# Joint position (q) and joint velocity (q_dot), for the 7 joints, added to the observation state.
ADD_JOINT_STATE_TO_OBSERVATION = True

# Some episodes may initiate already with the object within the target position
# counting the episode as successful even if the robot did nothing.
# This is a safety mechanism to reject those cases, with a max attempt variable
# to throw an error if a valid environment cannot be generated.
REJECT_INITIAL_SUCCESS = True
MAX_RESET_ATTEMPTS = 100

# --------
# Training
# --------

# Number of interactions per training run.
TOTAL_TIMESTEPS = 1_000_000

# In a determined frequency, training will pause and the current policy will be
# evaluated. In each evaluation, a specific number of episodes will be runned.
# The same seed will be used for all action spaces evaluated.
EVAL_FREQ = 10_000
N_EVAL_EPISODES = 100
EVAL_SEED_BASE = 100_000

# Final evaluation.
N_FINAL_EVAL_EPISODES = 500
FINAL_EVAL_SEED_BASE = 300_000

# Learning-efficiency threshold.
SUCCESS_THRESHOLD = 0.80

# ===============
# Hyperparameters
# ===============
SAC_KWARGS = {
    "learning_rate": 1e-3, # How strongly each parameter changes during optimization.
    "buffer_size": 1_000_000, # Size of the replay buffer, that stores past experiences, that will be randomly sampled for training.
    "learning_starts": 10_000, # How many interactions to run before training the algorithm.
    "batch_size": 512, # Number of samples used, from the replay buffer, to update the gradient.
    "tau": 0.05, # Controls how quickly the target network will move toward the learned network.
    "gamma": 0.95, # The discount factor, depicting the importance of future rewards.
    "train_freq": 1, # Frequency of training per environment.
    "gradient_steps": 1, # Gradient update per environment after the algorithm starts training.
    "ent_coef": "auto_0.1", # Entropy coefficient, determining the trade-off between exploration (high) and exploitation (low).
    "policy_kwargs": {
        "net_arch": [512, 512, 512],
        "n_critics": 1
    } # Network architecture with three hidden layers.
}

HER_KWARGS = {
    "n_sampled_goal": 4,
    "goal_selection_strategy": "future",
}

# ------
# Device
#-------

# CPU ("cpu"), GPU ("cuda"), or AUTO ("auto").
DEVICE = "cuda"

# ----------
# Checkpoint
# ----------
CHECKPOINT_FREQ = 100_000

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
TENSORBOARD_DIR = OUTPUT_DIR / "tensorboard"
PLOTS_DIR = OUTPUT_DIR / "plots"

for directory in (OUTPUT_DIR, MODELS_DIR, RESULTS_DIR, TENSORBOARD_DIR, PLOTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)