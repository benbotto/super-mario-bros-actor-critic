from pathlib import Path

# Helpful directories.
SRC_DIR = Path(__file__).resolve().parent
APP_DIR = SRC_DIR.parent.parent
DATA_DIR = APP_DIR / 'data'
INT_DIR = APP_DIR / 'custom-integrations'
ASSETS_DIR = APP_DIR / 'assets'

# Env name.
GAME = 'SuperMarioBros-Nes-v0'

# How frequently to record a video (episodes).
VIDEO_FREQ = 10

# Number of frames to skip.
FRAME_SKIP_SIZE = 4

# Number of frames to stack.
FRAME_STACK_SIZE = 4

# How many environments to run asynchronously.
NUM_ENVS = 16

# How many steps to run in each rollout (steps between training).
ROLLOUT_NUM_STEPS = 128

# How many rollouts (updates) to run.
NUM_ROLLOUTS = 3000

# Reward divisor, for normalizing rewards. See scenario.lua. There's no hard and
# fast rule for reward scaling, but, ideally, rewards should be in the range of
# [-.1, .1] - [-1, 1] for typical step rewards (like running forward), and
# sparse rewards like ending a level, dying, or clearing a large gap should be
# in the range [-2, 5].
REWARD_DIVISOR = 15.0

# Usually denoted γ, the discount factor determines how much to favor future
# rewards over immediate ones. A value of 0 makes the agent only consider
# immediate rewards (myopic).
GAMMA = 0.98

# gae_lambda (λ) is a smoothing hyperparameter between 0 and 1 used in
# Generalized Advantage Estimation (GAE) to control the bias-variance trade-off
# when estimating how good an action was compared to the critic's average
# expectation.
GAE_LAMBDA = 0.95

# Shape of an observation from GrayscaleObservation->ResizeObservation->
# FrameStackObservation. Note that Tensorflow's Conv2D layer expects this to be
# transposed, and the ActorCritic model uses a Permute layer for the
# transposition.
OBS_SHAPE = (4, 84, 84)

# Starting learning rate, which decays to END_LEARNING_RATE over NUM_ROLLOUTS
# updates.
LEARNING_RATE = 2.5E-4

# End learning rate.
END_LEARNING_RATE = 1E-4

# Value function coefficient. Since the Actor and Critic share a common network
# backbone, the Critic (value) loss can dominate the shared backbone's weight
# updates, especially early on when there are large swings in Returns (G). This
# is multiplied by the value_loss to balance how much the Critic's loss updates
# the shared network.
VALUE_FUNC_COEF = 0.5

# This gets multiplied by entropy_loss. The Entropy Bonus pushes action
# probabilities toward entropy (i.e. flattens them) to encourage exploration
# versus exploitation. This coefficient controls the strength; a higher value
# causes more exploration.
ENT_BONUS_COEF = 0.025

# ENT_BONUS_COEF decays to this value over NUM_ROLLOUTS updates.
END_ENT_BONUS_COEF = 0.005

# Clips gradient norms (maximum allowed gradient).
MAX_GRAD_NORM = 0.5

# Probability of repeating the last action. This is intended to make the
# environment stocastic and prevents the agent from memorizing a determinisitic
# set of actions; however, it's not necessary when using curriculum learning
# (multiple save states) because there's plenty of state variance. It can also
# make it difficult for the agent to learn full jumps, since any action that
# releases A stops the jump short.
STICKY_ACTION_PROB = 0.0

# For clipped surrogates. This is epsilon (ε) in the PPO clipped policy loss
# formula. It's used to clip the Probability Ratio (r_t(θ)) to the range
# [1 - ε, 1 + ε].
CLIP_RANGE = 0.2

# When a rollout is complete, training happens for this many epochs, split into
# shuffeled batches of size BATCH_SIZE.
NUM_EPOCHS = 4
BATCH_SIZE = 512
