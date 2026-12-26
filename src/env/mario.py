from config.constants import (
  DATA_DIR,
  FRAME_SKIP_SIZE,
  FRAME_STACK_SIZE,
  GAME,
  INT_DIR,
  REWARD_DIVISOR,
)
from gymnasium.wrappers import (
  FrameStackObservation,
  GrayscaleObservation,
  RecordVideo,
  ResizeObservation,
  StickyAction,
  TransformReward,
)
from gymnasium import Wrapper
from .frame_skip import FrameSkip
from .mario_actions import MarioActions
from .max_reward_logger import MaxRewardLogger
from .noop_reset import NoopReset
import stable_retro as retro

"""
Super Mario Bros. Stable Retro environment wrapped for training.
"""
class Mario(Wrapper):
  def __init__(
    self,
    state: str,
    video_freq: int = 0,
    env_id: int = 0,
    sticky_action_prob: float = 0.0,
  ):
    # Load the custom Super Mario Bros. integration, which has a custom `done`
    # and `reward` specified in scenario.json/scenario.lua.
    if INT_DIR not in retro.data.Integrations.CUSTOM.paths: # type: ignore
      retro.data.Integrations.add_custom_path(INT_DIR) # type: ignore

    env = retro.RetroEnv(
      game=GAME,
      state=state, # type: ignore
      render_mode='rgb_array',
      inttype=retro.data.Integrations.CUSTOM_ONLY, # type: ignore
    )

    # Record a video every so often.
    if video_freq != 0:
      env = RecordVideo(
        env,
        video_folder=str(DATA_DIR),
        fps=60,
        name_prefix=f'{GAME}-env{env_id}',
        episode_trigger=lambda episode: episode % video_freq == 0,
      )

    # Custom env with compound actions like RUN RIGHT. The action space is
    # Discrete(11).
    env = MarioActions(env)

    # Adds a probablity of repeating the last action, which makes the
    # environment somewhat stochastic. That way, the agent learns behavior based
    # on the visual observations instead of just remembering a sequence of
    # button presses.
    if sticky_action_prob != 0:
      env = StickyAction(env, repeat_action_probability=sticky_action_prob)

    # Using frame skip, the agent is locked to picking actions every
    # FRAME_SKIP_ENV frames, e.g. 0, 4, 8, etc. Firing a random number of no-op
    # actions alows the agents to learn from, e.g., 1, 5, 9, ... or 2, 6, 10,
    # ... frames.
    env = NoopReset(env, noop_max=FRAME_SKIP_SIZE - 1)

    # Skip 4 frames. (No flashing sprites in Mario, so MaxAndSkipObservation
    # isn't needed.)
    env = FrameSkip(env, skip=FRAME_SKIP_SIZE)

    # Preprocess the image: gray then shrink.
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, shape=(84, 84))

    # Stacks frames so that the agent can tell what's moving.
    env = FrameStackObservation(env, stack_size=FRAME_STACK_SIZE)

    # Rewards are scaled down. There's a big bonus reward when Mario finishes a
    # level, and a big consequence for dying. Those large rewards can cause
    # large gradients in the Critic that can destabilize training because the
    # Actor and Critic share a common network with different heads, and large
    # rewards can overwhelm the entropy bonus, preventing exploration. Scaling
    # rather than clipping keeps the reward ratio intact.
    env = TransformReward(env, lambda r: float(r) / REWARD_DIVISOR)

    # Prints out max rewards and average level completions.
    env = MaxRewardLogger(env, env_id)

    super().__init__(env)
