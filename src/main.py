from directories import DATA_DIR, INT_DIR
from gymnasium.wrappers import (
  FrameStackObservation,
  GrayscaleObservation,
  MaxAndSkipObservation,
  RecordVideo,
  ResizeObservation,
  StickyAction,
)
from mario_actions import MarioActions
from render_to_gif import render_to_gif
import stable_retro as retro

GAME = 'SuperMarioBros-Nes-v0'
STATE = 'Level1-1'

# How frequently to record a video (episodes).
VIDEO_FREQ = 3

def main():
  episode = 1

  # Load the custom Super Mario Bros. integration, which has a custom `done`
  # and `reward` specified in scenario.json.
  retro.data.Integrations.add_custom_path(INT_DIR)

  env = retro.RetroEnv(
    game=GAME,
    state=STATE,
    render_mode='rgb_array',
    inttype=retro.data.Integrations.CUSTOM_ONLY
  )

  # Record a video every so often.
  env = RecordVideo(env, video_folder=DATA_DIR, fps=60,
    name_prefix=GAME,
    episode_trigger=lambda episode: episode % VIDEO_FREQ == 0)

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

  # Custom env with compound actions like RUN RIGHT. The action space is
  # Discrete(11).
  env = MarioActions(env)

  for _ in range(20):
    env.reset()
    done = False

    while not done:
      _, _, done, *_ = env.step(2)
    print(f'Episode {episode} done.')
    episode += 1

  image_file = DATA_DIR / f'{GAME}-{episode}.gif'
  render_to_gif(env, image_file, 1)
  env.close()

if __name__ == "__main__":
  main()
