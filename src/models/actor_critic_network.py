from constants import OBS_SHAPE
import numpy as np
import tensorflow as tf
from typing import Tuple
from keras import layers, models, Model, initializers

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
    input_shape: Tuple[int, int, int] = OBS_SHAPE,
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

  """
  Forward pass.
  """
  def call(self, observations):
    return self._model(observations)

  """
  Apply gradients to the model's trainable parameters using the optimizer.
  """
  def apply_gradients(self, gradients):
    self._optimizer.apply_gradients(zip(gradients, self.trainable_variables))
