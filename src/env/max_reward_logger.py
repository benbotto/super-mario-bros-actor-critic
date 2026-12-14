import numpy as np
from collections import deque
from gymnasium import Env, Wrapper

# Number of episodes for level complete avg.
NUM_EPISODES = 100

"""
Logs the maximum episode return and maximum single-step reward.
"""
class MaxRewardLogger(Wrapper):
  def __init__(self, env: Env, env_id: int = 0):
    super().__init__(env)
    self._episode_return = 0.0
    self._max_episode_return = -np.inf
    self._max_step_reward = -np.inf
    self._env_id = env_id

    # Total level completions.
    self._level_completes = 0
    # Running total for NUM_EPISODES episodes.
    self._level_completes_running = 0
    # Holds the last NUM_EPISODES completion flags, 0 or 1.
    self._completes_buffer = deque(maxlen=NUM_EPISODES)
    # Average level completions over NUM_EPISODES episodes.
    self._max_complete_avg = 0

  def reset(self, *, seed=None, options=None):
    obs, info = self.env.reset(seed=seed, options=options)
    self._episode_return = 0.0

    return obs, info

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    r = float(reward)

    self._episode_return += r
    # Max step reward logging.
    if r > self._max_step_reward:
      self._max_step_reward = r
      print(f'Env {self._env_id} got max step reward {self._max_step_reward:.2f}.')

    if terminated or truncated:
      # Max episode reward logging.
      if self._episode_return > self._max_episode_return:
        self._max_episode_return = self._episode_return
        print(f'Env {self._env_id} got max episode reward {self._max_episode_return:.2f}.')

      # Level completion total and average logging.
      complete = int(self.is_level_complete(info))
      self._level_completes += complete
      self._level_completes_running += complete
      self._completes_buffer.append(complete)

      # Average is only taken and printed once the buffer is full.
      if len(self._completes_buffer) == self._completes_buffer.maxlen:
        self._level_completes_running -= self._completes_buffer[0]

        complete_avg = self._level_completes_running / self._completes_buffer.maxlen

        if complete_avg > self._max_complete_avg:
          self._max_complete_avg = complete_avg
          print(
            f'Env {self._env_id} got max level completion average ' +
            f'{complete_avg:.2f}, with {self._level_completes} total completions.'
          )

    return obs, reward, terminated, truncated, info

  @property
  def max_episode_return(self) -> float:
    return self._max_episode_return

  @property
  def max_step_reward(self) -> float:
    return self._max_step_reward

  def is_level_complete(self, info) -> bool:
    # state 4 and 5 are flagpole slide and autowalk to castle.
    # event_music 32 is level ending fanfare.
    return info['state'] == 4 or info['state'] == 5 or info['event_music'] == 32
