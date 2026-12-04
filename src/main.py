import stable_retro as retro
import os
from PIL import Image

GAME = 'SuperMarioBros-Nes-v0'
STATE = 'Level1-1'

# When rendering an episode to a GIF, every Nth screen is rendered.
RENDER_IMAGE_FREQ = 4

"""
Run an episode and render it to an animated GIF.
"""
def render_episode(env, image_file):
  env.reset()
  images = [Image.fromarray(env.render())]
  total_reward = 0
  episode_over = False
  step_num = 0

  while not episode_over:
    _, reward, done, *_ = env.step(env.action_space.sample())

    total_reward += reward
    episode_over = done

    if step_num % RENDER_IMAGE_FREQ == 0:
      images.append(Image.fromarray(env.render()))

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

def main():
    # Load the custom Super Mario Bros. integration, which has a custom `done`
    # and `reward``.
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    retro.data.Integrations.add_custom_path(
      os.path.join(SCRIPT_DIR, '..', 'custom-integrations')
    )

    episode_num = 1

    env = retro.RetroEnv(
      game=GAME,
      state=STATE,
      render_mode="rgb_array",
      inttype=retro.data.Integrations.CUSTOM_ONLY
    )

    image_file = f"./data/{GAME}-{episode_num}.gif"
    render_episode(env, image_file)
    env.close()

if __name__ == "__main__":
    main()
