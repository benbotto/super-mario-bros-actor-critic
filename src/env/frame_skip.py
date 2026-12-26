from gymnasium import Env, Wrapper

class FrameSkip(Wrapper):
  def __init__(self, env: Env, skip: int=4):
    super().__init__(env)
    self._skip = skip

  def step(self, action):
    total_reward = 0.0
    terminated = False
    truncated = False
    info = {}
    obs = []

    for _ in range(self._skip):
      obs, reward, terminated, truncated, info = self.env.step(action)
      total_reward += float(reward)
      if terminated or truncated:
        break

    return obs, total_reward, terminated, truncated, info
