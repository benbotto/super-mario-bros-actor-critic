from constants import OBS_SHAPE
import numpy as np
import tensorflow as tf
from keras import layers, models, Model, initializers
from keras.losses import Huber
from keras.optimizers.schedules import PolynomialDecay
from keras.optimizers import Adam

class ActorCriticNetwork(Model):
  """
  Initialize the model, using Orthogonal initializers (Stable-Baselines3 best
  practices), and a network matching the Nature DQN paper:

    The exact architecture, shown schematically in Fig. 1, is as follows. The
    input to the neural network consists of an (84, 84, 4) image produced by the
    preprocessing map w. The first hidden layer convolves 32 filters of 8x8 with
    stride 4 with the input image and applies a rectifier nonlinearity. The
    second hidden layer convolves 64 filters of 4x4 with stride 2, again
    followed by a rectifier nonlinearity. This is followed by a third
    convolutional layer that convolves 64 filters of 3x3 with stride 1 followed
    by a rectifier. The final hidden layer is fully-connected and consists of
    512 rectifier units.

  The output of course differs, as that model is a deep-q network.

  Also note that the input needs to be transposed because FrameStackObservation
  outputs as shape of (4, 84, 84).
  """
  def __init__(
    self,
    num_actions: int,
    input_shape=OBS_SHAPE,
    learning_rate=2.5e-4,
    decay_steps=5000,
  ):
    super().__init__()

    conv_init   = initializers.Orthogonal(gain=np.sqrt(2))
    actor_init  = initializers.Orthogonal(gain=0.01)
    critic_init = initializers.Orthogonal(gain=1.0)

    inputs = layers.Input(shape=input_shape, dtype=tf.uint8)

    # The FrameStackObservation gym wrapper outputs (4, 84, 84). Transpose to
    # (84, 84, 4).
    permute = layers.Permute((2, 3, 1))(inputs)

    # Normalize pixels [0, 255] to the range [0, 1]. This is faster on the GPU,
    # plus it reduces the memory footprint.
    rescale = layers.Rescaling(1.0 / 255.0)(permute)

    # This is the shared part, matching the DQN model.
    common = layers.Conv2D(
      filters=32, kernel_size=8, strides=4, activation='relu',
      kernel_initializer=conv_init, bias_initializer='zeros' # type: ignore
    )(rescale)
    common = layers.Conv2D(
      filters=64, kernel_size=4, strides=2, activation='relu',
      kernel_initializer=conv_init, bias_initializer='zeros' # type: ignore
    )(common)
    common = layers.Conv2D(
      filters=64, kernel_size=3, strides=1, activation='relu',
      kernel_initializer=conv_init, bias_initializer='zeros' # type: ignore
    )(common)
    common = layers.Flatten()(common)
    common = layers.Dense(
      units=512, activation='relu',
      kernel_initializer=conv_init, bias_initializer='zeros' # type: ignore
    )(common)

    # The actor is the policy function π. It's the raw prediction values
    # (logits) for each action given a state, and these predictions will be
    # converted to a probability distribution via softmax.
    action_logits = layers.Dense(
      units=num_actions, activation=None, name='actor_logits',
      kernel_initializer=actor_init, bias_initializer='zeros' # type: ignore
    )(common)

    # The critic is the value function V. It estimates the value (total reward)
    # of a state if π is followed.
    value = layers.Dense(
      units=1, activation=None, name='critic_value',
      kernel_initializer=critic_init, bias_initializer='zeros' # type: ignore
    )(common)

    self._model = models.Model(
      inputs=inputs,
      outputs=[action_logits, value],
      name='MarioActorCritic',
    )

    # For the Critic loss (see compute_loss).
    self._critic_loss_func = Huber(reduction='none')

    # Adam optimizer for applying gradients, with a learning rate decay.
    lr_schedule = PolynomialDecay(
      initial_learning_rate=learning_rate,
      decay_steps=decay_steps,
      end_learning_rate=0.0,
      power=1.0,
    )

    self._optimizer = Adam(learning_rate=lr_schedule, epsilon=1e-5) # type: ignore

  """
  Forward pass.
  """
  def call(self, observations):
    return self._model(observations)

  """
  Only one model is used, so the Actor and Critic loss are combined by adding
  them together.

  For the Actor loss, the Advantage is calculated.  It's the standardized
  returns less the values from the Critic, G(s_t,a_t) - V(s_t), a measure of how
  much better or worse the selected action a_t from state s_t was than
  predicted, if policy π were followed after that action.  More detail can be
  found, here:
  https://spinningup.openai.com/en/latest/spinningup/rl_intro.html#advantage-functions
  The Actor loss is then the log of the action probabilities multiplied by the
  advantange, summed:

  L_actor = -Σ(log[π(a_t|s_t)] * [G(s_t,a_t) - V(s_t)])

  When the advantage $A$ is near 0, meaning that the value predictions are
  accurate, the policy doesn't change much. Conversely, if A is large, the
  probability predictions that are near 0 have a steep gradient, and those near
  1 have a relatively gradual gradient.

  More detail can be found in this lenghty lecture (the timestamp shows the
  formula): https://www.youtube.com/watch?v=EKqxumCuAAY&t=3743s

  The Critic loss is simpler.  The Critic is trained to be as closs as possible
  to the returns, G.  Huber loss is used, where values is the "expected" and
  returns is the "actual" (or "predicted" and "true").
  """
  def compute_loss(self, action_probs, values, returns):
    actor_loss = -tf.reduce_sum(tf.math.log(action_probs) * (returns - values))
    critic_loss = self._critic_loss_func(returns, values)

    return actor_loss + critic_loss # type: ignore

  """
  Apply gradients to the model's trainable parameters using the optimizer.
  """
  def apply_gradients(self, gradients):
    self._optimizer.apply_gradients(zip(gradients, self.trainable_variables))
