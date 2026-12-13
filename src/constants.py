from pathlib import Path

# Helpful directories.
SRC_DIR = Path(__file__).resolve().parent
APP_DIR = SRC_DIR.parent
DATA_DIR = APP_DIR / 'data'
INT_DIR = APP_DIR / 'custom-integrations'

# Env name and save state.
GAME = 'SuperMarioBros-Nes-v0'
SAVE_STATE = 'Level1-1'

# How frequently to record a video (episodes).
VIDEO_FREQ = 10

# Number of frames to skip.
FRAME_SKIP_SIZE = 4

# Number of frames to stack.
FRAME_STACK_SIZE = 4

# How many environments to run asynchronously.
NUM_ENVS = 16

# How many steps to run in each rollout (steps between training). Keeping the
# total batch in the 1,024 to 2,048 range lets updates be split into clean
# minibatches (such as 4 or 8 minibatches of 256) without stale off-policy
# drift. (I.e. NUM_ENVS * ROLLOUT_NUM_STEPS should be in the range above.)
ROLLOUT_NUM_STEPS = 32

# How many rollouts (updates) to run.
NUM_ROLLOUTS = 5_000

# Reward divisor, for normalizing rewards. Matches the death penalty.
# (See scenario.lua.)
REWARD_DIVISOR = 15.0

# Usually denoted γ, the discount factor determines how much to favor future
# rewards over immediate ones. A value of 0 makes the agent only consider
# immediate rewards (myopic).
GAMMA = 0.90

# gae_lambda (λ) is a smoothing hyperparameter between 0 and 1 used in
# Generalized Advantage Estimation (GAE) to control the bias-variance trade-off
# when estimating how good an action was compared to the critic's average
# expectation.
GAE_LAMBDA = 0.95

# Shape of an observation from GrayscaleObservation->ResizeObservation->
# FrameStackObservation. Note that Tensorflow's Conv2D layer expects this to be
# transposed, and the ActorCritic model usesa Permute layer for the
# transposition.
OBS_SHAPE = (4, 84, 84)
