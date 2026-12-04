import stable_retro as retro
import os
from PIL import Image
import gymnasium as gym
from render_to_gif import render_to_gif

GAME = 'SuperMarioBros-Nes-v0'
STATE = 'Level1-1'


def main():
  episode_num = 1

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
    render_mode='rgb_array',
    inttype=retro.data.Integrations.CUSTOM_ONLY
  )

  image_file = f'./data/{GAME}-{episode_num}.gif'
  render_to_gif(env, image_file, 1)
  env.close()

if __name__ == "__main__":
  main()
