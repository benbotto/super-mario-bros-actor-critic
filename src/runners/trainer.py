from agents import ActorCriticAgent
from constants import OBS_SHAPE
from env import AsyncVectorMario
from models import ActorCriticNetwork
from storage import RolloutBuffer
import numpy as np

class Trainer:
  def __init__(
    self,
    save_state: str,
    num_envs: int,
    num_rollouts: int,
    rollout_num_steps: int,
  ):
    self._num_envs = num_envs
    self._num_rollouts = num_rollouts
    self._rollout_num_steps = rollout_num_steps

    self._envs = AsyncVectorMario(save_state, num_envs)
    self._model = ActorCriticNetwork(self._envs.single_action_space.n) # type: ignore
    self._agent = ActorCriticAgent(self._model)
    self._buffer = RolloutBuffer(rollout_num_steps, num_envs, OBS_SHAPE)

  def train(self) -> None:
    obs, _ = self._envs.reset()
    autoreset = np.zeros(self._num_envs, dtype=bool)

    for _ in range(self._num_rollouts):
      # 1. Collect n_steps across all parallel environments.
      for step in range(self._rollout_num_steps):
        actions, values = self._agent.act(obs)
        next_obs, rewards, terminateds, truncateds, infos = self._envs.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        self._buffer.add(obs, actions, rewards, dones, autoreset, values)

        obs = next_obs
        autoreset = dones

      # 2. Bootstrap final values and compute GAE advantages/returns.
      _, last_values = self._agent.act(obs)
      self._buffer.compute_returns_and_advantages(last_values, autoreset)

      # 3. Single A2C update pass over the full rollout batch (no multi-epoch
      # reuse).
      for batch in self._buffer.get_minibatches(self._rollout_num_steps * self._num_envs):
        #self._agent.train_step(batch)
        print('Train on batch')
        #print(batch)

      self._buffer.reset()
