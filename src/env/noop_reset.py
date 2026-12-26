from gymnasium import Env, Wrapper
import numpy as np

class NoopReset(Wrapper):
  def __init__(self, env: Env, noop_max: int = 3):
    super().__init__(env)
    self._noop_max = noop_max
    self._noop_action = np.zeros(
      env.action_space.shape, dtype=env.action_space.dtype # type: ignore
    )

  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    noops = int(self.np_random.integers(0, self._noop_max + 1))

    for _ in range(noops):
      obs, _, terminated, truncated, step_info = self.env.step(self._noop_action)
      info.update(step_info)
      if terminated or truncated:
        obs, info = self.env.reset(**kwargs)
        break

    return obs, info
