import numpy as np
import pytest
import tensorflow as tf
from agents import ActorCriticAgent
from keras import models
from keras.layers import Dense, Flatten, Input, Permute, Rescaling
from storage import Minibatch

"""
Builds a fast dummy model matching the (4, 84, 84) uint8 input spec.
"""
def build_tiny_model(num_actions=7) -> models.Model:
  inputs = Input(shape=(4, 84, 84), dtype=tf.uint8)
  permute = Permute((2, 3, 1))(inputs)
  rescale = Rescaling(1.0 / 255.0)(permute)
  flat = Flatten()(rescale)
  logits = Dense(num_actions)(flat)
  values = Dense(1)(flat)
  return models.Model(inputs=inputs, outputs=[logits, values])

@pytest.fixture
def agent() -> ActorCriticAgent:
  model = build_tiny_model(num_actions=7)
  return ActorCriticAgent(
    model,
    learning_rate=1e-3,
    decay_steps=1000,
    vf_coef=0.5,
    ent_coef=0.01,
    clip_range=0.2,
    max_grad_norm=0.5,
  )

def test_act_returns_expected_shapes_and_dtypes(agent: ActorCriticAgent):
  batch_size = 3
  obs = np.random.randint(0, 256, size=(batch_size, 4, 84, 84), dtype=np.uint8)
  actions, log_probs, values = agent.act(obs)

  # act converts the Tensors to numpy arrays for use with RolloutBuffer.
  assert isinstance(actions, np.ndarray)
  assert isinstance(log_probs, np.ndarray)
  assert isinstance(values, np.ndarray)

  # One action/log_prob/value per batch.
  assert actions.shape == (batch_size,)
  assert log_probs.shape == (batch_size,)
  assert values.shape == (batch_size,)

  # Expected datatypes in RolloutBuffer.
  assert actions.dtype == np.int32
  assert log_probs.dtype == np.float32
  assert values.dtype == np.float32

  # Log probabilities must be <= 0.0 and finite.
  assert np.all(np.isfinite(log_probs))
  assert np.all(log_probs <= 0.0)

  # All actions in the range.
  assert np.all((actions >= 0) & (actions < 7))

"""
Verifies dynamic batch dimension (None) works for batch size 1. (Retracing
happens when a tf.function is created in a loop, as it would be if _act_tf were
a function inside of _act.)
"""
def test_act_handles_single_eval_env_without_retracing_error(agent: ActorCriticAgent):
  obs = np.zeros((1, 4, 84, 84), dtype=np.uint8)
  actions, log_probs, values = agent.act(obs)

  assert actions.shape == (1,)
  assert log_probs.shape == (1,)
  assert values.shape == (1,)

def test_train_step_updates_weights_and_returns_finite_metrics(agent: ActorCriticAgent):
  batch_size = 16
  obs = np.random.randint(
    0, 256, size=(batch_size, 4, 84, 84), dtype=np.uint8
  )
  actions, log_probs, _ = agent.act(obs)
  batch: Minibatch = {
    'obs': obs,
    'actions': actions,
    'log_probs': log_probs,
    'advantages': np.linspace(-1.0, 1.0, batch_size, dtype=np.float32),
    'returns': np.linspace(0.0, 5.0, batch_size, dtype=np.float32),
    'valid_mask': np.ones((batch_size,), dtype=np.float32),
  }

  weights_before = [w.numpy().copy() for w in agent._model.trainable_variables]
  metrics = agent.train_step(batch)
  weights_after = [w.numpy() for w in agent._model.trainable_variables]

  assert set(metrics.keys()) == {'policy_loss', 'value_loss', 'entropy'}
  assert np.isfinite(metrics['policy_loss'])
  assert np.isfinite(metrics['value_loss'])
  assert metrics['entropy'] >= 0.0

  # Ensure at least one weight tensor actually changed after optimizer step.
  assert any(
    not np.allclose(w_before, w_after)
    for w_before, w_after in zip(weights_before, weights_after)
  )

"""
Ensures dummy reset batches with all-zero masks do not update weights. (See the
tf.maximum in _train_step_tf, and the valid_mask masking operations.)
"""
def test_train_step_zero_valid_mask_produces_zero_gradient(agent: ActorCriticAgent):
  batch_size = 8
  batch: Minibatch = {
    'obs': np.random.randint(
      0, 256, size=(batch_size, 4, 84, 84), dtype=np.uint8
    ),
    'actions': np.zeros((batch_size,), dtype=np.int32),
    'log_probs': np.full((batch_size,), -1.94591, dtype=np.float32),
    'advantages': np.full((batch_size,), 10.0, dtype=np.float32),
    'returns': np.full((batch_size,), 50.0, dtype=np.float32),
    'valid_mask': np.zeros((batch_size,), dtype=np.float32),
  }

  weights_before = [w.numpy().copy() for w in agent._model.trainable_variables]
  metrics = agent.train_step(batch)
  weights_after = [w.numpy() for w in agent._model.trainable_variables]

  assert metrics['policy_loss'] == pytest.approx(0.0)
  assert metrics['value_loss'] == pytest.approx(0.0)
  assert metrics['entropy'] == pytest.approx(0.0)

  # No weight changes.
  for w_before, w_after in zip(weights_before, weights_after):
    np.testing.assert_array_equal(w_before, w_after)

"""
Verifies tf.math.maximum(adv_std, 1e-8) prevents NaNs when std is 0. (See the
adv_var calculation.)
"""
def test_train_step_identical_advantages_avoids_nan(agent: ActorCriticAgent):
  batch_size = 8
  batch: Minibatch = {
    'obs': np.ones((batch_size, 4, 84, 84), dtype=np.uint8),
    'actions': np.ones((batch_size,), dtype=np.int32),
    'log_probs': np.full((batch_size,), -1.94591, dtype=np.float32),
    'advantages': np.full((batch_size,), 3.5, dtype=np.float32),
    'returns': np.full((batch_size,), 2.0, dtype=np.float32),
    'valid_mask': np.ones((batch_size,), dtype=np.float32),
  }

  metrics = agent.train_step(batch)
  assert metrics['policy_loss'] == pytest.approx(0.0)
  assert np.isfinite(metrics['value_loss'])
  assert np.isfinite(metrics['entropy'])

"""
Verifies masked z-score normalization excludes invalid reset rows.
"""
def test_normalize_advantages_ignores_masked_entries(agent):
  advantages = tf.constant([3.0, 1.0, 99.0], dtype=tf.float32)
  valid_mask = tf.constant([1.0, 1.0, 0.0], dtype=tf.float32)
  valid_count = tf.constant(2.0, dtype=tf.float32)

  norm_adv = agent._normalize_advantages(advantages, valid_mask, valid_count)
  np.testing.assert_allclose(norm_adv.numpy(), [1.0, -1.0, 0.0], rtol=1e-5)

"""
Verifies identical valid advantages cleanly normalize to 0.0.
"""
def test_normalize_advantages_zero_std_returns_zeros(agent):
  advantages = tf.constant([4.5, 4.5, 99.0], dtype=tf.float32)
  valid_mask = tf.constant([1.0, 1.0, 0.0], dtype=tf.float32)
  valid_count = tf.constant(2.0, dtype=tf.float32)

  norm_adv = agent._normalize_advantages(advantages, valid_mask, valid_count)
  np.testing.assert_allclose(norm_adv.numpy(), [0.0, 0.0, 0.0], atol=1e-7)

"""
Verifies PPO clipped surrogate _compute_policy_loss against hand math and
masking (covering both unclipped and clipped ratio branches).
"""
def test_compute_policy_loss_matches_hand_math(agent):
  logits = tf.constant([[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]], dtype=tf.float32)
  actions = tf.constant([0, 1, 0], dtype=tf.int32)
  # Row 0: new_log_prob = -0.31326169, old_log_prob = -0.31326169 -> ratio = 1.0 (unclipped)
  # Row 1: new_log_prob = -0.12692801, old_log_prob = -0.82007519 -> ratio = 2.0 (clipped to 1.2)
  # Row 2: masked out
  old_log_probs = tf.constant([-0.31326169, -0.82007519, -0.5], dtype=tf.float32)
  norm_adv = tf.constant([1.0, 1.0, 99.0], dtype=tf.float32)
  valid_mask = tf.constant([1.0, 1.0, 0.0], dtype=tf.float32)
  valid_count = tf.constant(2.0, dtype=tf.float32)

  loss = agent._compute_policy_loss(
    logits, actions, old_log_probs, norm_adv, valid_mask, valid_count
  )

  # Hand math (clip_range = 0.2, row 2 is masked out):
  # Row 0: min(1.0 * 1.0, clip(1.0, 0.8, 1.2) * 1.0) = 1.0
  # Row 1: min(2.0 * 1.0, clip(2.0, 0.8, 1.2) * 1.0) = 1.2
  # policy_loss = -(1.0 + 1.2) / 2.0 = -1.1
  assert float(loss) == pytest.approx(-1.1, rel=1e-5)

"""
Tests Huber value loss (delta=1.0) and masking without a model.
"""
def test_compute_value_loss_matches_hand_math(agent):
  # Errors: |2.0 - 1.5| = 0.5 (<= 1.0 -> 0.5 * 0.5^2 = 0.125)
  #         |5.0 - 2.0| = 3.0 (> 1.0  -> 1.0 * (3.0 - 0.5) = 2.5)
  #         |99.0 - 0.0| = 99.0 (masked out)
  values = tf.constant([[1.5], [2.0], [0.0]], dtype=tf.float32)
  returns = tf.constant([2.0, 5.0, 99.0], dtype=tf.float32)
  valid_mask = tf.constant([1.0, 1.0, 0.0], dtype=tf.float32)
  valid_count = tf.constant(2.0, dtype=tf.float32)

  loss = agent._compute_value_loss(values, returns, valid_mask, valid_count)
  assert float(loss) == pytest.approx((0.125 + 2.5) / 2.0)

"""
Verifies _compute_entropy_loss against hand math and masking.
"""
def test_compute_entropy_loss_matches_hand_math(agent):
  # Row 0: equal logits [0.0, 0.0] -> probs = [0.5, 0.5]
  # Row 1: logits [2.0, 0.0] -> probs = [e^2 / (e^2 + 1), 1 / (e^2 + 1)]
  # Row 2: [5.0, -5.0] (masked out)
  logits = tf.constant([[0.0, 0.0], [2.0, 0.0], [5.0, -5.0]], dtype=tf.float32)
  valid_mask = tf.constant([1.0, 1.0, 0.0], dtype=tf.float32)
  valid_count = tf.constant(2.0, dtype=tf.float32)

  loss = agent._compute_entropy_loss(logits, valid_mask, valid_count)

  # Hand math (row 2 is masked out):
  # H_0 = -(0.5 * ln(0.5) + 0.5 * ln(0.5)) = ln(2) = 0.69314718
  # H_1 = -(0.88079708 * ln(0.88079708) + 0.11920292 * ln(0.11920292)) = 0.36533386
  # entropy_loss = -(0.69314718 + 0.36533386) / 2.0 = -0.52924052
  assert float(loss) == pytest.approx(-0.52924052, rel=1e-5)
