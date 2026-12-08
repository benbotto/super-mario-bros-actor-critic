from models.actor_critic_network import ActorCriticNetwork
from numpy.typing import NDArray
from typing import Any, Tuple
import numpy as np
import tensorflow as tf

# Type aliases for clarity.
type ObsBatch = NDArray[np.uint8]  # Shape: (N, 4, 84, 84)
type IntVector = NDArray[np.int32]  # Shape: (N,)
type FloatVector = NDArray[np.float32]  # Shape: (N,)

class ActorCriticAgent:
  def __init__(self, model: ActorCriticNetwork):
    self._model = model

  """
  Takes (n_envs, 4, 84, 84) uint8 obs and returns NumPy arrays for the
  rollout buffer.
  """
  def act(
    self,
    observations: ObsBatch,
  ) -> Tuple[IntVector, FloatVector, FloatVector]:
    actions, log_probs, values = self._act_tf(tf.convert_to_tensor(observations))

    return actions.numpy(), log_probs.numpy(), values.numpy()

  """
  Splitting act_tf (compiled graph) from act avoids Python overhead on every
  environment step while still returning standard NumPy arrays ready for
  envs.step(actions) and buffer.add(...).
  """
  @tf.function(
    input_signature=[
      tf.TensorSpec(shape=[None, 4, 84, 84], dtype=tf.uint8)
    ],
  )
  def _act_tf(
    self,
    observations: tf.Tensor,
  ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    # Forward pass through the ActorCriticNetwork.
    # action_logits shape: (n_envs, num_actions); values shape: (n_envs, 1).
    action_logits, values = self._model(observations)

    # Sample one discrete action per environment from the policy logits
    actions = tf.random.categorical(action_logits, num_samples=1, dtype=tf.int32)
    actions = tf.squeeze(actions, axis=-1)

    # Compute log-probability of the chosen actions.
    # 1. Softmax turns logits into probabilities;
    # 2. Cross-entropy computes negative log-probability;
    # 3. Negating cancels the minus sign.
    # Softmax first and then log can underflow to log(0) = -inf when logits
    # are very negative. sparse_softmax_cross_entropy_with_logits uses the
    # log-sum-exp trick internally to stay numerically stable.
    log_probs = -tf.nn.sparse_softmax_cross_entropy_with_logits(
      labels=actions, logits=action_logits
    )

    return actions, log_probs, tf.squeeze(values, axis=-1)
