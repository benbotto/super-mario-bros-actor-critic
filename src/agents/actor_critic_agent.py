from config.constants import (
  END_ENT_BONUS_COEF,
  END_LEARNING_RATE,
  ENT_BONUS_COEF,
  LEARNING_RATE,
  MAX_GRAD_NORM,
  NUM_ROLLOUTS,
  VALUE_FUNC_COEF,
)
from keras import Model
from keras.losses import Huber
from keras.optimizers.schedules import PolynomialDecay
from keras.optimizers import Adam
from numpy.typing import NDArray
from storage import Minibatch
from typing import Tuple, TypedDict
import numpy as np
import tensorflow as tf

# Type aliases for clarity.
type ObsBatch = NDArray[np.uint8]
type IntVector = NDArray[np.int32]
type FloatVector = NDArray[np.float32]

class TrainMetrics(TypedDict):
  policy_loss: float
  value_loss: float
  entropy: float

class ActorCriticAgent:
  def __init__(self,
    model: Model,
    learning_rate: float = LEARNING_RATE,
    end_learning_rate: float = END_LEARNING_RATE,
    decay_steps: int = NUM_ROLLOUTS,
    vf_coef: float = VALUE_FUNC_COEF,
    ent_coef: float = ENT_BONUS_COEF,
    end_ent_coef: float = END_ENT_BONUS_COEF,
    max_grad_norm: float = MAX_GRAD_NORM,
  ):
    self._model = model
    self._vf_coef = vf_coef
    self._max_grad_norm = max_grad_norm

    # For the Critic loss (see train_step).
    self._critic_loss_func = Huber(reduction='none')

    # Adam optimizer for applying gradients, with a learning rate decay.
    lr_schedule = PolynomialDecay(
      initial_learning_rate=learning_rate,
      end_learning_rate=end_learning_rate,
      decay_steps=decay_steps,
      power=1.0,
    )

    self._optimizer = Adam(
      learning_rate=lr_schedule, # type: ignore
      epsilon=1e-5,
    )

    # Entropy bonus coefficient decay schedule.
    self._ent_coef_schedule = PolynomialDecay(
      initial_learning_rate=ent_coef,
      end_learning_rate=end_ent_coef,
      decay_steps=decay_steps,
      power=1.0,
    )

  """
  Takes (n_envs, 4, 84, 84) uint8 obs and returns NumPy arrays for the
  rollout buffer: action logits from the Actor, and Value estimates from the
  Critic.
  """
  def act(
    self,
    observations: ObsBatch,
  ) -> Tuple[IntVector, FloatVector]:
    actions, values = self._act_tf(tf.convert_to_tensor(observations))

    return actions.numpy(), values.numpy()

  """
  Splitting act_tf (compiled graph) from act avoids Python overhead on every
  environment step while still returning standard NumPy arrays ready for
  envs.step(actions) and buffer.add(...).
  """
  @tf.function(
    input_signature=[tf.TensorSpec(shape=[None, 4, 84, 84], dtype=tf.uint8)],
  )
  def _act_tf(
    self,
    observations: tf.Tensor,
  ) -> Tuple[tf.Tensor, tf.Tensor]:
    # Forward pass through the ActorCriticNetwork.
    # action_logits shape: (n_envs, num_actions); values shape: (n_envs, 1).
    action_logits, values = self._model(observations)

    # Sample one discrete action per environment from the policy logits.
    actions = tf.random.categorical(action_logits, num_samples=1, dtype=tf.int32)
    actions = tf.squeeze(actions, axis=-1)

    return actions, tf.squeeze(values, axis=-1)

  """
  Picks an action deterministically using argmax.
  """
  def act_deterministic(self, observations: ObsBatch) -> IntVector:
    actions = self._act_deterministic_tf(tf.convert_to_tensor(observations))

    return actions.numpy()

  @tf.function(
    input_signature=[tf.TensorSpec(shape=[None, 4, 84, 84], dtype=tf.uint8)],
  )
  def _act_deterministic_tf(self, observations: tf.Tensor) -> tf.Tensor:
    action_logits, _ = self._model(observations)

    return tf.argmax(action_logits, axis=-1)

  """
  Trains on a batch of samples from RolloutBuffer and returns metrics.
  """
  def train_step(self, batch: Minibatch) -> TrainMetrics:
    p_loss, v_loss, ent = self._train_step_tf(
      tf.convert_to_tensor(batch['obs']),
      tf.convert_to_tensor(batch['actions']),
      tf.convert_to_tensor(batch['advantages']),
      tf.convert_to_tensor(batch['returns']),
      tf.convert_to_tensor(batch['valid_mask']),
    )
    return {
      'policy_loss': float(p_loss),
      'value_loss': float(v_loss),
      'entropy': float(ent),
    }

  """
  This private function computes the Actor and Critic loss. Note that the
  calculations are extracted into other private methods so that they can be
  unit tested.
  """
  @tf.function(
    input_signature=[
      tf.TensorSpec(shape=[None, 4, 84, 84], dtype=tf.uint8),
      tf.TensorSpec(shape=[None], dtype=tf.int32),
      tf.TensorSpec(shape=[None], dtype=tf.float32),
      tf.TensorSpec(shape=[None], dtype=tf.float32),
      tf.TensorSpec(shape=[None], dtype=tf.float32),
    ]
  )
  def _train_step_tf(
    self,
    obs: tf.Tensor,
    actions: tf.Tensor,
    advantages: tf.Tensor,
    returns: tf.Tensor,
    valid_mask: tf.Tensor,
  ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    # tf.maximum is used in case every env resets on the same step. If
    # valid_mask is all 0s, a divide-by-zero would occur below.
    valid_count = tf.maximum(tf.reduce_sum(valid_mask), 1.0)

    norm_adv = self._normalize_advantages(advantages, valid_mask, valid_count)

    # Entropy bonus coefficient decays. Get the current coef.
    ent_coef = self._ent_coef_schedule(self._optimizer.iterations)

    with tf.GradientTape() as tape:
      logits, values = self._model(obs, training=True)

      # Actor policy gradient loss.
      policy_loss = self._compute_policy_loss(
        logits, actions, norm_adv, valid_mask, valid_count
      )

      # Critic loss.
      value_loss = self._compute_value_loss(
        values, returns, valid_mask, valid_count
      )

      # Entropy bonus.
      entropy_loss = self._compute_entropy_loss(
        logits, valid_mask, valid_count
      )

      total_loss = (
        policy_loss + self._vf_coef * value_loss + ent_coef * entropy_loss
      )

    grads = tape.gradient(total_loss, self._model.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, self._max_grad_norm)
    self._optimizer.apply_gradients(zip(grads, self._model.trainable_variables))

    return policy_loss, value_loss, -entropy_loss

  """
  Masked (see RolloutBuffer.add) advantage (A) z-score normalization, a.k.a.
  standardization--norm_adv has a mean of 0 and a standard deviation of 1.
  z = (x - μ) / σ, where x is the advantages, μ is the mean of the advantages,
  and σ is the standard deviation of the advantages.

  Note that norm_adv doesn't depend on the model and is computed outside of the
  GradientTape, so it has no gradient path back to the model. That is, it's
  treated as a constant so policy gradients don't backpropagate into the Critic.
  """
  def _normalize_advantages(
    self,
    advantages: tf.Tensor,
    valid_mask: tf.Tensor,
    valid_count: tf.Tensor,
  ) -> tf.Tensor:
    adv_mean = tf.reduce_sum(advantages * valid_mask) / valid_count
    adv_var = (
      tf.reduce_sum(tf.square(advantages - adv_mean) * valid_mask) / valid_count
    )
    adv_std = tf.sqrt(adv_var)

    return (
      (advantages - adv_mean) / tf.math.maximum(adv_std, 1e-8) * valid_mask
    )

  """
  The Actor (policy) loss is the log of the action probabilities multiplied by
  the advantange, summed, with 0 gradients on resets (see valid_mask in
  RolloutBuffer.add):

  L_actor = -1/N * Σ(log[π(a_t|s_t)] * standardize(A(t))

  It's negated for gradient descent (-ln(x) has a negative gradient).

  When the advantage A(s, a) is near 0, meaning that the value predictions are
  accurate, the policy doesn't change much. Conversely, if A is large, the
  probability predictions that are near 0 have a steep gradient, and those near
  1 have a relatively gradual gradient.

  More detail can be found in this lenghty lecture (the timestamp shows the
  formula): https://www.youtube.com/watch?v=EKqxumCuAAY&t=3743s

  In lay terms: If a value prediction for a state s is too high, a bad action
  was likely chosen. E.g. the Critic predicted a normalized return value (v) of
  0.75, but the actual normalized return (g) was 0.05: the advantage (a) is
  negative (-0.7). Subsequently, all of the action probabilities for π(s) will
  be increased, and those nearest 0 will be increased the most because they will
  have the steepest gradients. Next time state s is encountered, the Actor will
  be more likely to propose a different action.

  Conversely, if a value prediction is too low, the return was higher than
  expected: the policy was better than expected, and the advantage is positive.
  All action probabilities will be reduced, but those nearest 0 will be reduced
  the most. Next time state s comes along, the Actor will be even more likely to
  pick the same action.
  """
  def _compute_policy_loss(
    self,
    logits: tf.Tensor,
    actions: tf.Tensor,
    norm_adv: tf.Tensor,
    valid_mask: tf.Tensor,
    valid_count: tf.Tensor,
  ) -> tf.Tensor:
    # - Softmax turns logits into probabilities;
    # - Cross-entropy computes negative log-probability;
    # - Negating cancels the minus sign.
    #
    # Softmax first and then log can underflow to ln(0) = -inf when logits
    # are very negative. sparse_softmax_cross_entropy_with_logits uses the
    # log-sum-exp trick internally to stay numerically stable.
    dist_log_probs = -tf.nn.sparse_softmax_cross_entropy_with_logits(
      labels=actions, logits=logits
    )

    return (
      -tf.reduce_sum(dist_log_probs * norm_adv * valid_mask) / valid_count
    )

  """
  The Critic (value) loss uses Huber loss. It's also masked so that the
  gradients are 0 on resets. The predicted Values (V) should move closer to the
  Rewards (G) calculated in RolloutBuffer.compute_returns_and_advantages.
  """
  def _compute_value_loss(
    self,
    values: tf.Tensor,
    returns: tf.Tensor,
    valid_mask: tf.Tensor,
    valid_count: tf.Tensor,
  ) -> tf.Tensor:
    expanded_returns = tf.expand_dims(returns, axis=-1)
    elementwise_huber = self._critic_loss_func(expanded_returns, values)

    return tf.reduce_sum(elementwise_huber * valid_mask) / valid_count # type: ignore

  """
  Entrypy is a measure of the unpredictability or randomness of a probability
  distribution. For a discrete policy π(a|s) at a given state s, the entropy H
  is:

  H[π(•|s)] = -Σp(a)logp(a)

  https://en.wikipedia.org/wiki/Entropy_(information_theory)

  For example, say there are four actions and they're equally likely,
  [.25, .25, .25, .25], then there's high entropy since the action choice is
  random. On the other hand, if the actions are [1, 0, 0, 0] then there's no
  entropy: the first action will be chosen.

  The entropy bonus helps to ensure that the agent doesn't get stuck in a
  loop where it gets a high Advantage for getting lucky, increases the
  probability of that action, and continutes to sample that action over
  and over, causing the probability to approach 1.

  H >= 1, so subtracting the entropy bonus from the total loss always reduces
  the total loss, and it reduces less when entropy is low. The gradient of -H
  points in a direction that increases entropy, penalizing low entropy relative
  to high entropy.

  Put more simply: when entropy is low, meaning one action dominates, the
  entropy bonus pushes the logits to lower entropy, flattening the action
  probabilities, making it more likely that other actions will be explored.

  The way to visualize this is to take two logits, z0 and z1, and to plot their
  difference on the x axis versus -H (-Σ[z_i*ln(z_i)]). At maximum entropy,
  when z0 = z1, there is basically no gradient. When the difference is high, say
  .9 - .1, then the gradient is steep.
  """
  def _compute_entropy_loss(
    self,
    logits: tf.Tensor,
    valid_mask: tf.Tensor,
    valid_count: tf.Tensor,
  ) -> tf.Tensor:
    probs = tf.nn.softmax(logits, axis=-1)
    log_probs = tf.nn.log_softmax(logits, axis=-1)
    entropy = -tf.reduce_sum(probs * log_probs, axis=-1)

    return -tf.reduce_sum(entropy * valid_mask) / valid_count

  """
  Saves the model architecture and weights to a .keras file.
  """
  def save_model(self, filepath: str) -> None:
    self._model.save(filepath)

  """
  Loads a saved .keras model and re-links it to the agent.
  """
  def load_model(self, filepath: str) -> None:
    self._model = tf.keras.models.load_model(filepath)
