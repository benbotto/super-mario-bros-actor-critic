from collections.abc import Callable
from gymnasium.vector import AsyncVectorEnv
from gymnasium import Env
from env.mario import Mario

"""
AsyncVectorEnv with instances of the Mario env.
"""
class AsyncVectorMario(AsyncVectorEnv):
  def __init__(self, state: str, num_envs: int):
    super().__init__([self._make_mario_env(state, i) for i in range(num_envs)])

  """
  Returns a producer function that, when called, makes an environment wrapped
  for training. An array of producer functions will be passed to AsyncVectorEnv.
  """
  def _make_mario_env(self, state: str, env_id: int) -> Callable[[], Env]:
    def produce_env() -> Env:
      return Mario(state, record_video=env_id == 0, env_id = env_id)

    return produce_env
