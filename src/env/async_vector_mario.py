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
    save_states: list[str],
    num_envs: int,
    video_freq: int,
    sticky_action_prob: float,
  ):
    unique_states = set()
    producers = []

    for i in range(num_envs):
      state = save_states[i % len(save_states)]

      # Only the first environment for each unique state records videos.
      if video_freq and not state in unique_states:
        unique_states.add(state)
        vf = video_freq
      else:
        vf = 0

      producers.append(self._make_mario_env(state, i, vf, sticky_action_prob))

    super().__init__(producers)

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
      print(f'Creating env {env_id} with state state {state}.')

      return Mario(state, video_freq, env_id, sticky_action_prob)

    return produce_env
