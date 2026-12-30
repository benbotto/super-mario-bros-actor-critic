import numpy as np
import pytest
from storage import RolloutBuffer

num_envs = 2

@pytest.fixture
def small_obs():
  '''Returns a tiny (num_envs, 2, 2, 4) observation array for fast testing.'''
  return np.ones((num_envs, 2, 2, 4), dtype=np.uint8)

def test_add_increments_pos_and_overflow_raises(small_obs):
  buffer = RolloutBuffer(
    num_steps=2, num_envs=num_envs, obs_shape=(2, 2, 4), gamma=0.98, gae_lambda=0.95
  )
  actions = np.zeros(num_envs, dtype=np.int32)
  log_probs = np.full(num_envs, -0.5, dtype=np.float32)
  rewards = np.ones(num_envs, dtype=np.float64)
  dones = np.zeros(num_envs, dtype=bool)
  autoreset = np.zeros(num_envs, dtype=bool)
  values = np.zeros(num_envs, dtype=np.float32)

  buffer.add(small_obs, actions, log_probs, rewards, dones, autoreset, values)
  assert buffer._pos == 1

  buffer.add(small_obs, actions, log_probs, rewards, dones, autoreset, values)
  assert buffer._pos == 2

  # Fixed-size numpy arrays are used, and if _pos is out of bounds, numpy raises
  # an IndexError.
  with pytest.raises(IndexError):
    buffer.add(small_obs, actions, log_probs, rewards, dones, autoreset, values)

  buffer.reset()
  assert buffer._pos == 0

def test_autoreset_sets_valid_mask_to_zero(small_obs):
  buffer = RolloutBuffer(
    num_steps=2, num_envs=2, obs_shape=(2, 2, 4), gamma=0.98, gae_lambda=0.95
  )
  actions = np.zeros(num_envs, dtype=np.int32)
  log_probs = np.full(num_envs, -0.5, dtype=np.float32)
  rewards = np.array([1.0, 2.0], dtype=np.float64)
  dones = np.array([True, False], dtype=bool)
  autoreset = np.array([False, True], dtype=bool)
  values = np.zeros(num_envs, dtype=np.float32)

  buffer.add(small_obs, actions, log_probs, rewards, dones, autoreset, values)

  np.testing.assert_array_equal(
    buffer._valid_masks[0], np.array([1.0, 0.0], dtype=np.float32)
  )

"""
Verifies GAE advantages and returns against hand-calculated values.
"""
def test_gae_computation_without_terminals():
  buffer = RolloutBuffer(
    num_steps=2, num_envs=1, obs_shape=(2, 2, 1), gamma=0.9, gae_lambda=0.5
  )
  obs = np.zeros((1, 2, 2, 1), dtype=np.uint8)
  actions = np.zeros(1, dtype=np.int32)
  log_probs = np.array([-0.5], dtype=np.float32)
  dones = np.array([False], dtype=bool)
  autoreset = np.array([False], dtype=bool)

  # Step 0: r0 = 1.0, v0 = 0.5
  buffer.add(
    obs, actions, log_probs, np.array([1.0], dtype=np.float64),
    dones, autoreset, np.array([0.5], dtype=np.float32)
  )
  # Step 1: r1 = 2.0, v1 = 1.0
  buffer.add(
    obs, actions, log_probs, np.array([2.0], dtype=np.float64),
    dones, autoreset, np.array([1.0], dtype=np.float32)
  )

  # Bootstrap last_value = 2.0
  buffer.compute_returns_and_advantages(
    last_values=np.array([2.0], dtype=np.float32),
    last_autoreset=np.array([False], dtype=bool),
  )

  # Hand math:
  # delta_1 = 2.0 + 0.9 * 2.0 - 1.0 = 2.8  -> adv_1 = 2.8, ret_1 = 3.8
  # delta_0 = 1.0 + 0.9 * 1.0 - 0.5 = 1.4
  # adv_0   = 1.4 + 0.9 * 0.5 * 2.8 = 2.66 -> ret_0 = 2.66 + 0.5 = 3.16
  np.testing.assert_allclose(buffer._advantages[:, 0], [2.66, 2.8], rtol=1e-5)
  np.testing.assert_allclose(buffer._returns[:, 0], [3.16, 3.8], rtol=1e-5)

"""
Basic advantage and cumulative reward summing without discounts (gamma/lambda).
"""
def test_reward_summing_with_no_discounts():
  buffer = RolloutBuffer(
    num_steps=2, num_envs=1, obs_shape=(2, 2, 1), gamma=1, gae_lambda=1
  )
  obs = np.zeros((1, 2, 2, 1), dtype=np.uint8)
  actions = np.zeros(1, dtype=np.int32)
  log_probs = np.array([-0.5], dtype=np.float32)
  autoreset = np.array([False], dtype=bool)

  # Step 0: r0 = 1.0, v0 = 0.5
  buffer.add(
    obs, actions, log_probs, np.array([1.0], dtype=np.float64),
    np.array([False], dtype=bool), autoreset, np.array([0.5], dtype=np.float32)
  )
  # Step 1 (terminal): r1 = 2.0, v1 = 1.0
  buffer.add(
    obs, actions, log_probs, np.array([2.0], dtype=np.float64),
    np.array([True], dtype=bool), autoreset, np.array([1.0], dtype=np.float32)
  )

  # Bootstrapped last value is ignored because step[1] (last) is terminal.
  # (The next step is an autoreset, but it doesn't matter in this case.)
  buffer.compute_returns_and_advantages(
    last_values=np.array([2.0], dtype=np.float32),
    last_autoreset=np.array([True], dtype=bool),
  )

  # adv_1 = 2.0 - 1.0      = 1.0 -> ret_1 = 1.0 + 1.0 = 2.0
  # adv_0 = 1.0 + 2.0 - .5 = 2.5 -> ret_0 = 2.5 + 0.5 = 3.0
  np.testing.assert_allclose(buffer._advantages[:, 0], [2.5, 1.0], rtol=1e-5)
  np.testing.assert_allclose(buffer._returns[:, 0], [3.0, 2.0], rtol=1e-5)

"""
Ensures new episode rewards/values do not leak into the prior episode.
"""
def test_episode_boundary_blocks_leakage_across_next_step_reset():
  buffer = RolloutBuffer(
    num_steps=3, num_envs=1, obs_shape=(2, 2, 1), gamma=0.9, gae_lambda=0.95
  )
  obs = np.zeros((1, 2, 2, 1), dtype=np.uint8)
  actions = np.zeros(1, dtype=np.int32)
  log_probs = np.array([-0.5], dtype=np.float32)

  # Step 0: Terminal step (r = -25.0, v = 5.0, done = True, autoreset = False)
  buffer.add(
    obs, actions, log_probs, np.array([-25.0], dtype=np.float64),
    np.array([True]), np.array([False]), np.array([5.0], dtype=np.float32)
  )
  # Step 1: Dummy NEXT_STEP reset (r = 0.0, v = 999.0, done = False, reset = True)
  buffer.add(
    obs, actions, log_probs, np.array([0.0], dtype=np.float64),
    np.array([False]), np.array([True]), np.array([999.0], dtype=np.float32)
  )
  # Step 2: First real step of new episode (r = 10.0, v = 2.0)
  buffer.add(
    obs, actions, log_probs, np.array([10.0], dtype=np.float64),
    np.array([False]), np.array([False]), np.array([2.0], dtype=np.float32)
  )

  # Bootstrap last_value = 4.0
  buffer.compute_returns_and_advantages(
    last_values=np.array([4.0], dtype=np.float32),
    last_autoreset=np.array([False], dtype=bool),
  )

  # Hand math:
  # delta_2 = 10.0  + .9 * 4.0   * 1 - 2.0   = 11.6   -> adv_2 = 11.6
  # delta_1 = 0.0   + .9 * 2.0   * 1 - 999.0 = −997.2 -> adv_1 = 0.0
  # delta_0 = -25.0 + .9 * 999.0 * 0 - 5.0   = -30.0  -> adv_0 = -30.0

  # Step 0 ignores Step 1 (v=999.0) and Step 2 (r=10.0): adv_0 = -25.0 - 5.0
  assert buffer._advantages[0, 0] == pytest.approx(-30.0)
  # Step 1 is a dummy reset step, so its advantage is masked to 0.0
  assert buffer._advantages[1, 0] == pytest.approx(0.0)
  # Step 2 computes normally: adv_2 = 10.0 + 0.9 * 4.0 - 2.0 = 11.6
  assert buffer._advantages[2, 0] == pytest.approx(11.6)

  np.testing.assert_allclose(buffer._returns[:, 0], [-25.0, 999.0, 13.6], rtol=1e-5)

"""
Ignores last_values if the final step ended an episode.
"""
def test_last_autoreset_blocks_final_bootstrap_leakage():
  buffer = RolloutBuffer(
    num_steps=2, num_envs=1, obs_shape=(2, 2, 1), gamma=0.9, gae_lambda=0.95
  )
  obs = np.zeros((1, 2, 2, 1), dtype=np.uint8)
  actions = np.zeros(1, dtype=np.int32)
  log_probs = np.array([-0.5], dtype=np.float32)

  # Step 0: Non-terminal step.
  buffer.add(
    obs, actions, log_probs, np.array([1.0], dtype=np.float64),
    np.array([False]), np.array([False]), np.array([2.0], dtype=np.float32)
  )
  # Step 1: Terminal step (so last_autoreset = True on exit).
  buffer.add(
    obs, actions, log_probs, np.array([50.0], dtype=np.float64),
    np.array([True]), np.array([False]), np.array([10.0], dtype=np.float32)
  )

  buffer.compute_returns_and_advantages(
    last_values=np.array([100.0], dtype=np.float32),
    last_autoreset=np.array([True], dtype=bool),
  )

  # Step 1 ended the episode, so last_values=100.0 does not bootstrap.
  assert buffer._advantages[1, 0] == pytest.approx(40.0)

def test_get_minibatches_yields_all_samples_with_expected_shapes():
  num_steps, num_envs = 4, 2
  obs_shape = (2, 2, 4)
  # Using gamma=lambda=1 to simplify calculation, and, below, done=true on every
  # step so that rewards are not accumulated.
  buffer = RolloutBuffer(
    num_steps=num_steps, num_envs=num_envs, obs_shape=obs_shape, gamma=1.0, gae_lambda=1.0
  )

  for step in range(num_steps):
    # Encode unique IDs into rewards to verify every transition appears once.
    # rewards = [[1, 2], [11, 12], [21, 22], [31, 32]]
    obs = np.full((num_envs, *obs_shape), step, dtype=np.uint8)
    actions = np.arange(num_envs, dtype=np.int32)
    log_probs = np.array([-0.1 * (step * 10 + 1), -0.1 * (step * 10 + 2)], dtype=np.float32)
    rewards = np.array([step * 10 + 1, step * 10 + 2], dtype=np.float64)
    dones = np.ones(num_envs, dtype=bool)
    autoreset = np.zeros(num_envs, dtype=bool)
    values = np.zeros(num_envs, dtype=np.float32)
    buffer.add(obs, actions, log_probs, rewards, dones, autoreset, values)

  buffer.compute_returns_and_advantages(
    last_values=np.zeros(num_envs, dtype=np.float32),
    last_autoreset=np.zeros(num_envs, dtype=bool),
  )

  batches = list(buffer.get_minibatches(batch_size=4))
  assert len(batches) == 2

  expected_keys = {
    'obs',
    'actions',
    'log_probs',
    'advantages',
    'returns',
    'valid_mask',
  }
  for batch in batches:
    assert set(batch.keys()) == expected_keys
    assert batch['obs'].shape == (4, *obs_shape)
    assert batch['actions'].shape == (4,)
    assert batch['log_probs'].shape == (4,)
    assert batch['valid_mask'].shape == (4,)

  # Verify all 8 transitions are covered with zero duplicates.
  all_returns = np.concatenate([b['returns'] for b in batches])
  np.testing.assert_allclose(
    np.sort(all_returns), [1.0, 2.0, 11.0, 12.0, 21.0, 22.0, 31.0, 32.0]
  )
  all_log_probs = np.concatenate([b['log_probs'] for b in batches])
  np.testing.assert_allclose(
    np.sort(all_log_probs), [-3.2, -3.1, -2.2, -2.1, -1.2, -1.1, -0.2, -0.1]
  )
