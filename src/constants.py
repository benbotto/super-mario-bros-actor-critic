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
VIDEO_FREQ = 3

# Number of frames to skip.
FRAME_SKIP_SIZE = 4

# Number of frames to stack.
FRAME_STACK_SIZE = 4

# How many episodes to run.
TOTAL_EPISODES = 5000

# How many environments to run asynchronously.
NUM_ENVS = 8

# Reward divisor, for normalizing rewards. Matches the death penalty.
# (See scenario.lua.)
REWARD_DIVISOR = 15.0

# Usually denoted γ, the discount factor determines how much to favor future
# rewards over immediate ones. A value of 0 makes the agent only consider
# immediate rewards (myopic).
GAMMA = 0.90
