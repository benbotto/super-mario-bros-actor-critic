import numpy as np
from gymnasium import Env, Wrapper

"""
Logs the maximum episode return and maximum single-step reward.
"""
class MaxRewardLogger(Wrapper):
  def __init__(self, env: Env, env_id: int = 0):
    super().__init__(env)
    self._episode_return = 0.0
    self._max_episode_return = -np.inf
    self._max_step_reward = -np.inf
    self._flag_gets = 0
    self._env_id = env_id

  def reset(self, *, seed=None, options=None):
    obs, info = self.env.reset(seed=seed, options=options)
    self._episode_return = 0.0

    return obs, info

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    r = float(reward)

    self._episode_return += r
    if r > self._max_step_reward:
      self._max_step_reward = r
      print(f'Env {self._env_id} got max step reward {self._max_step_reward:.2f}.')

    if terminated or truncated:
      if self._episode_return > self._max_episode_return:
        self._max_episode_return = self._episode_return
        print(f'Env {self._env_id} got max episode reward {self._max_episode_return:.2f}.')

      if self.is_flag_get(info):
        self._flag_gets += 1
        print(f'Env {self._env_id} got the flag {self._flag_gets} times.')

    return obs, reward, terminated, truncated, info

  @property
  def max_episode_return(self) -> float:
    return self._max_episode_return

  @property
  def max_step_reward(self) -> float:
    return self._max_step_reward

  def is_flag_get(self, info):
    # state: 4 or 5  flagpole slide & autowalk to castle.
    # event_music 32 = level ending fanfare
    return info['state'] == 4 or info['state'] == 5 or info['event_music'] == 32
