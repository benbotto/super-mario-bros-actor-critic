from agents.actor_critic_agent import ActorCriticAgent
from constants import OBS_SHAPE, ROLLOUT_NUM_STEPS
from env.async_vector_mario import AsyncVectorMario
from models.actor_critic_network import ActorCriticNetwork
from storage.rollout_buffer import RolloutBuffer

class Trainer:
  def __init__(self, save_state: str, num_envs: int):
    self._envs = AsyncVectorMario(save_state, num_envs)
    self._model = ActorCriticNetwork(self._envs.single_action_space.n)
    self._agent = ActorCriticAgent(self._model)
    self._buffer = RolloutBuffer(ROLLOUT_NUM_STEPS, num_envs, OBS_SHAPE)

  def train(self) -> None:
    observations, _ = self._envs.reset()

    for _ in range(ROLLOUT_NUM_STEPS):
      actions, log_probs, values = self._agent.act(observations)
      # print(actions)

      observations, rewards, terminateds, truncateds, infos = self._envs.step(actions)
      if rewards[0] > 0 or rewards[0] < 0:
        print(rewards)

    self._envs.close()
    print('Done')
