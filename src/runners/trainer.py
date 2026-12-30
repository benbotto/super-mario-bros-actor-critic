from agents import PPOAgent
from config.constants import DATA_DIR, OBS_SHAPE
from env import AsyncVectorMario
from models import ActorCriticNetwork
from pathlib import Path
from storage import RolloutBuffer
from time import perf_counter
import math
import numpy as np

class Trainer:
  def __init__(
    self,
    save_states: list[str],
    num_envs: int,
    num_rollouts: int,
    rollout_num_steps: int,
    video_freq: int,
    learning_rate: float,
    end_learning_rate: float,
    vf_coef: float,
    ent_coef: float,
    end_ent_coef: float,
    max_grad_norm: float,
    gamma: float,
    gae_lambda: float,
    sticky_action_prob: float,
    clip_range: float = 0.2,
    num_epochs: int = 4,
    batch_size: int = 512,
    weights: Path | str | None = None,
  ):
    self._save_states = save_states
    self._num_envs = num_envs
    self._num_rollouts = num_rollouts
    self._rollout_num_steps = rollout_num_steps
    self._num_epochs = num_epochs
    self._batch_size = batch_size

    total_samples = rollout_num_steps * num_envs
    minibatches_per_epoch = math.ceil(total_samples / batch_size)
    updates_per_rollout = num_epochs * minibatches_per_epoch
    decay_steps = num_rollouts * updates_per_rollout

    self._envs = AsyncVectorMario(
      save_states,
      num_envs,
      video_freq,
      sticky_action_prob,
    )
    model = ActorCriticNetwork(self._envs.single_action_space.n) # type: ignore
    self._agent = PPOAgent(
      model,
      learning_rate,
      end_learning_rate,
      decay_steps,
      vf_coef,
      ent_coef,
      end_ent_coef,
      clip_range,
      max_grad_norm,
    )
    self._buffer = RolloutBuffer(
      rollout_num_steps,
      num_envs,
      OBS_SHAPE,
      gamma,
      gae_lambda,
    )

    if weights != None:
      self._agent.load_model(str(weights))

  def train(self) -> None:
    obs, _ = self._envs.reset()
    autoreset = np.zeros(self._num_envs, dtype=bool)
    start = perf_counter()

    for rollout in range(self._num_rollouts):
      # Collect n_steps across all parallel environments.
      for _ in range(self._rollout_num_steps):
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

      for _ in range(self._num_epochs):
        for batch in self._buffer.get_minibatches(self._batch_size):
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
        save_file = str(DATA_DIR / f'{self._save_states[0]}_r{rollout+1}.keras')
        print(f'Saving model to {save_file}')
        self._agent.save_model(save_file)

      self._buffer.reset()
    self._envs.close()

    # Save the final model.
    save_file = str(DATA_DIR / f'{self._save_states[0]}.keras')
    print(f'Saving model to {save_file}')
    self._agent.save_model(save_file)
