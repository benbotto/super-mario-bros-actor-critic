from collections.abc import Callable
from constants import (
  DATA_DIR,
  FRAME_SKIP_SIZE,
  FRAME_STACK_SIZE,
  GAME,
  INT_DIR,
  MAX_REWARD,
  NUM_ENVS,
  VIDEO_FREQ,
)
from gymnasium.vector import AsyncVectorEnv
from gymnasium.wrappers import (
  FrameStackObservation,
  GrayscaleObservation,
  MaxAndSkipObservation,
  RecordVideo,
  ResizeObservation,
  StickyAction,
  TransformReward,
)
from gymnasium import Env
from env.mario_actions import MarioActions
import stable_retro as retro

"""
AsyncVectorEnv with instances of the Mario env.
"""
class AsyncVectorMario(AsyncVectorEnv):
  def __init__(self, state: str, num_envs: int):
    # Load the custom Super Mario Bros. integration, which has a custom `done`
    # and `reward` specified in scenario.json.
    retro.data.Integrations.add_custom_path(INT_DIR)

    super().__init__([self._make_mario_env(state, i) for i in range(num_envs)])

  """
  Returns a producer function that, when called, makes an environment wrapped
  for training. An array of producer functions will be passed to AsyncVectorEnv.
  """
  def _make_mario_env(self, state: str, env_id: int) -> Callable[[], Env]:
    def produce_env() -> Env:
      env = retro.RetroEnv(
        game=GAME,
        state=state,
        render_mode='rgb_array',
        inttype=retro.data.Integrations.CUSTOM_ONLY,
      )

      # Record a video every so often for one environment.
      if env_id == 0:
        env = RecordVideo(
          env,
          video_folder=DATA_DIR,
          fps=60,
          name_prefix=f'{GAME}-env{env_id}',
          episode_trigger=lambda episode: episode % VIDEO_FREQ == 0,
        )

      # Adds a probablity of repeating the last action, which makes the environment
      # somewhat stochastic. That way, the agent learns behavior based on the visual
      # observations instead of just remembering a sequence of button presses.
      env = StickyAction(env, repeat_action_probability=0.25)

      # Skip 4 frames, and return the max observation (for flashing sprites).
      env = MaxAndSkipObservation(env, skip=FRAME_SKIP_SIZE)

      # Preprocess the image: gray then shrink.
      env = GrayscaleObservation(env)
      env = ResizeObservation(env, shape=(84, 84))

      # Stacks frames so that the agent can tell what's moving.
      env = FrameStackObservation(env, stack_size=FRAME_STACK_SIZE)

      # Rewards are divided by the max to normalize to the range [-1, 1].
      env = TransformReward(env, lambda r: r / (MAX_REWARD * FRAME_SKIP_SIZE))

      # Custom env with compound actions like RUN RIGHT. The action space is
      # Discrete(11).
      env = MarioActions(env)

      return env

    return produce_env
