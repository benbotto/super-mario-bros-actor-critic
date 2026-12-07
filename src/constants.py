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

# Max reward per step (see scenario.json). For normalizing returns to [-1, 1].
MAX_REWARD = 15.0

# Number of frames to skip.
FRAME_SKIP_SIZE = 4

# Number of frames to stack.
FRAME_STACK_SIZE = 4

# How many episodes to run.
TOTAL_EPISODES = 5000

# How many environments to run asynchronously.
NUM_ENVS = 8
