from dataclasses import asdict
from agents import PPOAgent
from config.configs import TrainConfig
from config.constants import DATA_DIR, OBS_SHAPE
from env import AsyncVectorMario
from models import ActorCriticNetwork
from storage import RolloutBuffer
from time import perf_counter
import math
import numpy as np

class Trainer:
  def __init__(self, config: TrainConfig):
    self._config = config

    total_samples = config.rollout.num_steps * config.env.num_envs
    minibatches_per_epoch = math.ceil(total_samples / config.batch_size)
    updates_per_rollout = config.num_epochs * minibatches_per_epoch
    decay_steps = config.num_rollouts * updates_per_rollout

    self._envs = AsyncVectorMario(**asdict(config.env))
    model = ActorCriticNetwork(self._envs.single_action_space.n) # type: ignore
    self._agent = PPOAgent(
      model=model,
      decay_steps=decay_steps,
      **asdict(config.ppo),
    )
    self._buffer = RolloutBuffer(
      obs_shape=OBS_SHAPE,
      num_envs=config.env.num_envs,
      **asdict(config.rollout),
    )

    if config.weights != None:
      self._agent.load_model(str(config.weights))

  def train(self) -> None:
    obs, _ = self._envs.reset()
    autoreset = np.zeros(self._config.env.num_envs, dtype=bool)
    start = perf_counter()

    for rollout in range(self._config.num_rollouts):
      # Collect n_steps across all parallel environments.
      for _ in range(self._config.rollout.num_steps):
        actions, log_probs, values = self._agent.act(obs)
        next_obs, rewards, terminateds, truncateds, _ = self._envs.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        self._buffer.add(
          obs, actions, log_probs, rewards, dones, autoreset, values
        )

        obs = next_obs
        autoreset = dones

      # Bootstrap final values and compute GAE advantages/returns. These are
      # needed to calculate the rewards and advantages from the final step
      # (i.e. the final return is rewards[final_step] + last_values).
      _, _, last_values = self._agent.act(obs)
      self._buffer.compute_returns_and_advantages(last_values, autoreset)

      # Multiple PPO epochs over shuffled minibatches. The returned metrics are
      # stored, averaged, and printed every so often. The Value Loss is
      # typically the most useful: if it goes to zero before a level is complete
      # it usually means the model has converged on a local minima, which is
      # indicitive of a bad/insufficient reward function (scenario.lua).
      epoch_policy_losses: list[float] = []
      epoch_value_losses: list[float] = []
      epoch_entropies: list[float] = []

      for _ in range(self._config.num_epochs):
        for batch in self._buffer.get_minibatches(self._config.batch_size):
          loss_metrics = self._agent.train_step(batch)
          epoch_policy_losses.append(loss_metrics['policy_loss'])
          epoch_value_losses.append(loss_metrics['value_loss'])
          epoch_entropies.append(loss_metrics['entropy'])

      if (rollout + 1) % 100 == 0:
        end = perf_counter()
        elapsed = end - start
        mean_v_loss = float(np.mean(epoch_value_losses))
        mean_p_loss = float(np.mean(epoch_policy_losses))
        mean_entropy = float(np.mean(epoch_entropies))
        print(
          f'\nTrained on batch for rollout {rollout + 1}.\n' +
          f'Elapsed time: {elapsed:.2f}s\n' +
          f'Time per rollout: {elapsed / (rollout + 1):.2f}s\n' +
          f'Value loss: {mean_v_loss:.2f}\n' +
          f'Policy loss: {mean_p_loss:.2f}\n' +
          f'Entropy: {mean_entropy:.2f}\n'
        )

      if (rollout + 1) % 1000 == 0:
        save_file = str(DATA_DIR / f'{self._config.env.save_states[0]}_r{rollout+1}.keras')
        print(f'Saving model to {save_file}')
        self._agent.save_model(save_file)

      self._buffer.reset()
    self._envs.close()

    # Save the final model.
    save_file = str(DATA_DIR / f'{self._config.env.save_states[0]}.keras')
    print(f'Saving model to {save_file}')
    self._agent.save_model(save_file)
