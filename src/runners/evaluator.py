from agents import ActorCriticAgent
from env import Mario
from models import ActorCriticNetwork
from pathlib import Path
import numpy as np

class Evaluator:
  def __init__(
    self,
    save_state: str,
    model_save_file: Path | str,
  ):
    self._env = Mario(save_state, video_freq=1, stochastic=False)
    model = ActorCriticNetwork(self._env.action_space.n) # type: ignore
    self._agent = ActorCriticAgent(model)

    self._agent.load_model(str(model_save_file))

  def evaluate(self):
    obs, _ = self._env.reset()
    done = False
    total_reward = 0.0

    while not done:
      actions = self._agent.act_deterministic(np.expand_dims(obs, 0))
      obs, reward, terminated, truncated, _ = self._env.step(actions[0])

      total_reward += float(reward)
      done = terminated or truncated

    self._env.close()
    print(f'Total reward: {total_reward}')
