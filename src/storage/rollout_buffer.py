from constants import GAMMA, GAE_LAMBDA
from typing import Iterator, Tuple, TypedDict
from numpy.typing import NDArray
import numpy as np

type ObsStep = NDArray[np.uint8]       # Shape: (n_envs, 4, 84, 84)
type ObsBatch = NDArray[np.uint8]      # Shape: (batch_size, 4, 84, 84)
type IntVector = NDArray[np.int32]     # Shape: (n_envs,) or (batch_size,)
type FloatVector = NDArray[np.float32] # Shape: (n_envs,) or (batch_size,)
type BoolVector = NDArray[np.bool_]    # Shape: (n_envs,)

class Minibatch(TypedDict):
  obs: ObsBatch
  actions: IntVector
  old_log_probs: FloatVector
  advantages: FloatVector
  returns: FloatVector
  old_values: FloatVector
  valid_mask: FloatVector

class RolloutBuffer:
  def __init__(
    self,
    n_steps: int,
    n_envs: int,
    obs_shape: Tuple[int, int, int],
    gamma: float = GAMMA,
    gae_lambda: float = GAE_LAMBDA,
  ):
    self._n_steps = n_steps
    self._n_envs = n_envs
    self._obs_shape = obs_shape
    self._gamma = gamma
    self._gae_lambda = gae_lambda

    self._obs = np.zeros((self._n_steps, self._n_envs, *self._obs_shape), dtype=np.uint8)
    self._actions = np.zeros((self._n_steps, self._n_envs), dtype=np.int32)
    self._rewards = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)
    self._dones = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)
    self._valid_masks = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)
    self._log_probs = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)
    self._values = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)

    self._advantages = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)
    self._returns = np.zeros((self._n_steps, self._n_envs), dtype=np.float32)

    self._pos = 0

  def reset(self):
    self._pos = 0

  """
  Stores one step across all envs, marking reset steps as invalid (0.0).
  """
  def add(
    self,
    obs: ObsStep,
    actions: IntVector,
    rewards: FloatVector,
    dones: BoolVector,
    autoreset: BoolVector,
    log_probs: FloatVector,
    values: FloatVector,
  ) -> None:
    # numpy will rais an IndexError if _pos >= _n_steps.
    self._obs[self._pos] = obs
    self._actions[self._pos] = actions
    self._rewards[self._pos] = rewards
    self._dones[self._pos] = dones
    self._log_probs[self._pos] = log_probs
    self._values[self._pos] = values

    # This is used in compute_returns_and_advantages to prevent leakage across
    # resets (see below). The AsyncVectorEnv uses Next-Step Mode: when an env
    # terminates, it is reset on the next step call
    # (https://farama.org/Vector-Autoreset-Mode#next-step-mode). The advantage
    # on these "autoreset" steps is set to zero by multiplying by this mask.
    self._valid_masks[self._pos] = 1.0 - autoreset.astype(np.float32)
    self._pos += 1

  """
  Computes GAE (Generalized Advantage Estimation) backward through time while
  blocking leakage across resets. Since an AsyncVectorEnv is used for training,
  environments don't terminate on the same step. When an environment terminates,
  the advantages/returns must not "leak" back to prior steps.

  A Return (typically G) for a timestep is the Reward (R) for that timestep
  plus all future rewards.

  The Advantage is used for the Actor loss. It's the Returns less the Values
  from the Critic: A(s, a) = G(s, a) - V(s). Advantage is a measure of how much
  better or worse the selected action a from state s was than predicted, if
  policy π were followed after that action.  More detail can be found, here:
  https://spinningup.openai.com/en/latest/spinningup/rl_intro.html#advantage-functions

  When the advantage A(s, a) is near 0, meaning that the value predictions are
  accurate, the policy doesn't change much. Conversely, if A is large, the
  probability predictions that are near 0 have a steep gradient, and those near
  1 have a relatively gradual gradient.

  More detail can be found in this lenghty lecture (the timestamp shows the
  formula): https://www.youtube.com/watch?v=EKqxumCuAAY&t=3743s

  Because rollouts are used--running some number of steps between training--
  episodes are incomplete (128 steps isn't enough to complete a level in a
  game). This function therefore needs to be bootstrapped with the last_values
  and last_autoresets. last_values is obtained by passing the final observation
  in a rollout to the Critic; last_autoresets = 1 if the final step was
  terminal.

  With full episodes, it's Monte Carol: zero bias because rewards are 100% real,
  but massive variance because a lucky action late in the episode changes the
  Return for every step before it. With fixed-size rollouts there is early bias
  because the Critic's estimate V(s) is inaccurate, but there's much lower
  variance and the agent can update its weights frequently without completing a
  full episode.

  This is where gae_lambda (λ) comes in. It's a smoothing parameter that
  controls the balance between bias and variance.
  """
  def compute_returns_and_advantages(
    self,
    last_values: FloatVector,
    last_autoreset: BoolVector,
  ) -> None:
    last_gae = np.zeros(self._n_envs, dtype=np.float32)

    for step in reversed(range(self._n_steps)):
      # On a done step, last_gae (and thus advantage) is just
      # return[step] - value[step], and the return is just the reward.
      next_non_terminal = 1.0 - self._dones[step]

      if step == self._n_steps - 1:
        # Set-wise next_values = last_autoreset ? 0 : last_values.
        next_values = np.where(last_autoreset, 0.0, last_values)
      else:
        next_values = self._values[step + 1]

      # Gamma prioritizes short-term rewards.
      # GAE lambda helps to balance bias and variance: Short-term TD estimates
      # have lower variance but higher bias since they depend on an imperfect
      # critic.
      delta = (
        self._rewards[step]
          + self._gamma * next_values * next_non_terminal - self._values[step]
      )
      last_gae = delta + self._gamma * self._gae_lambda * next_non_terminal * last_gae

      # Reset steps get zeroed out.
      last_gae = last_gae * self._valid_masks[step]
      self._advantages[step] = last_gae

    self._returns = self._advantages + self._values

  """
  Flattens (n_steps, n_envs) and yields shuffled minibatches with valid_mask.
  """
  def get_minibatches(self, batch_size: int) -> Iterator[Minibatch]:
    if self._pos != self._n_steps:
      raise ValueError('Attempt to get minibatches on a partial ReplayBuffer.')

    total_samples = self._n_steps * self._n_envs
    indices = np.random.permutation(total_samples)

    obs_flat = self._obs.reshape(total_samples, *self._obs_shape)
    actions_flat = self._actions.reshape(total_samples)
    log_probs_flat = self._log_probs.reshape(total_samples)
    advantages_flat = self._advantages.reshape(total_samples)
    returns_flat = self._returns.reshape(total_samples)
    values_flat = self._values.reshape(total_samples)
    masks_flat = self._valid_masks.reshape(total_samples)

    for start in range(0, total_samples, batch_size):
      batch_idx = indices[start : start + batch_size]
      yield {
        'obs': obs_flat[batch_idx],
        'actions': actions_flat[batch_idx],
        'old_log_probs': log_probs_flat[batch_idx],
        'advantages': advantages_flat[batch_idx],
        'returns': returns_flat[batch_idx],
        'old_values': values_flat[batch_idx],
        'valid_mask': masks_flat[batch_idx],
      }
