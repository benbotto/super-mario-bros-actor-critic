from gymnasium.wrappers import (
  FrameStackObservation,
  GrayscaleObservation,
  MaxAndSkipObservation,
  RecordVideo,
  ResizeObservation,
  StickyAction,
)
import os
from render_to_gif import render_to_gif
import stable_retro as retro

GAME = 'SuperMarioBros-Nes-v0'
STATE = 'Level1-1'

# How frequently to record a video (episodes).
VIDEO_FREQ = 3

def main():
  episode_num = 1

  # Load the custom Super Mario Bros. integration, which has a custom `done`
  # and `reward` specified in scenario.json.
  SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
  retro.data.Integrations.add_custom_path(
    os.path.join(SCRIPT_DIR, '..', 'custom-integrations')
  )

  env = retro.RetroEnv(
    game=GAME,
    state=STATE,
    render_mode='rgb_array',
    inttype=retro.data.Integrations.CUSTOM_ONLY
  )

  # Record a video every so often.
  env = RecordVideo(env, video_folder='./data', fps=60, name_prefix=GAME,
    episode_trigger=lambda episode_num: episode_num % VIDEO_FREQ == 0)

  # Adds a probablity of repeating the last action, which makes the environment
  # somewhat stochastic. That way, the agent learns behavior based on the visual
  # observations instead of just remembering a sequence of button presses.
  env = StickyAction(env, repeat_action_probability=0.25)

  # Skip 4 frames, and return the max observation (for flashing sprites).
  env = MaxAndSkipObservation(env, skip=4)

  # Preprocess the image: gray then shrink.
  env = GrayscaleObservation(env)
  env = ResizeObservation(env, shape=(84, 84))

  # Stacks frames so that the agent can tell what's moving.
  env = FrameStackObservation(env, stack_size=4)

  for _ in range(20):
    env.reset()
    done = False

    while not done:
      _, _, done, *_ = env.step([1, 0, 0, 0, 0, 0, 0, 1, 0])
    episode_num += 1

  image_file = f'./data/{GAME}-{episode_num}.gif'
  render_to_gif(env, image_file, 1)
  env.close()

if __name__ == "__main__":
  main()
