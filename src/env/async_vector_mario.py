from collections.abc import Callable
from gymnasium.vector import AsyncVectorEnv
from gymnasium import Env
from .mario import Mario

"""
AsyncVectorEnv with instances of the Mario env.
"""
class AsyncVectorMario(AsyncVectorEnv):
  def __init__(
    self,
    states: list[str],
    num_envs: int,
    video_freq: int,
    sticky_action_prob: float,
  ):
    super().__init__([
      self._make_mario_env(
        states[i % len(states)],
        i,
        video_freq,
        sticky_action_prob,
      ) for i in range(num_envs)
    ])

  """
  Returns a producer function that, when called, makes an environment wrapped
  for training. An array of producer functions will be passed to AsyncVectorEnv.
  """
  def _make_mario_env(
    self,
    state: str,
    env_id: int,
    video_freq: int,
    sticky_action_prob: float,
  ) -> Callable[[], Env]:
    def produce_env() -> Env:
      # Only the first environment records videos.
      vf = video_freq if env_id == 0 else 0
      print(f'Creating env {env_id} with state state {state}.')

      return Mario(state, vf, env_id, sticky_action_prob)

    return produce_env
