import numpy as np
from gymnasium import Env
from PIL import Image

"""
Run an episode and render it to an animated GIF. This is for debugging
observations with wrappers applied.
"""
def render_to_gif(env: Env, image_file: str, render_image_freq: int):
  obs, _ = env.reset()
  images = [Image.fromarray(flatten_obs(obs))]
  total_reward = 0
  episode_over = False
  step_num = 0

  while not episode_over:
    obs, reward, done, *_ = env.step([1, 0, 0, 0, 0, 0, 0, 1, 0])

    total_reward += reward
    episode_over = done

    if step_num % render_image_freq == 0:
      images.append(Image.fromarray(flatten_obs(obs)))

    step_num += 1

  # Save to an animated GIF that loops with 1ms between frames.
  images[0].save(
    image_file,
    save_all=True,
    append_images=images[1:],
    loop=0,
    duration=1,
  )

  return total_reward

"""
Flattens a stack of observation images into a single image.
"""
def flatten_obs(obs):
  # Motion blur.
  #weights = np.linspace(0.1, 1.0, len(obs))
  #weights /= weights.sum()

  #return np.tensordot(weights, obs, axes=(0, 0)).astype(obs.dtype)

  # Max projection.
  #return np.max(obs, axis=0)

  # Side-by-side.
  return np.concatenate(obs, axis=1)
