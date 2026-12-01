import stable_retro as retro
import os
from PIL import Image

def main():
    GAME = 'SuperMarioBros-Nes-v0'
    STATE = 'Level1-1'

    # Load the custom Super Mario Bros. integration, which has a custom `done`
    # and `reward``.
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    retro.data.Integrations.add_custom_path(
      os.path.join(SCRIPT_DIR, '..', 'custom-integrations')
    )

    # Shows saves for levels, e.g. 'Level1-1'.
    # The actual save files are in venv/lib/python3.14/site-packages/stable_retro/data/stable/SuperMarioBros-Nes-v0/
    #states = retro.data.list_states(GAME)
    #print(states)

    env = retro.RetroEnv(
      game=GAME,
      state=STATE,
      render_mode="rgb_array",
      inttype=retro.data.Integrations.CUSTOM_ONLY
    )
    #print(env.observation_space.shape)
    # exit(0)
    state, _ = env.reset()

    # image = Image.fromarray(obs)
    # image.save('temp.png')
    # exit(0)

    done = False
    max = 0
    reward0 = 0
    xscrollLo0 = 0
    while not done:
        # This describes how the reward is calculated, but in a nutshell, it's
        # the delta for the xscrollLo variable, which is defined in data.json
        # (scenario.json is what points the reward function at xscrollLo, and
        # the default measurement is "delta").  So,
        # reward = info['xscrollLo'] - xscrollLo0
        # where xscrollLo0 is the x scroll from the previous step.
        # https://stable-retro.farama.org/integration/#scenario-scenario-json
        state, reward, done, _, info = env.step(env.action_space.sample())
        print(info)
        # print(reward)
        # print(max)

        #delta = info['xscrollLo'] - xscrollLo0
        #xscrollLo0 = info['xscrollLo']

        # print(delta)
        # print(reward)

        # if delta or reward:
        #     print(delta)
        #     print(reward)

        # if reward > max:
        #     max = reward
        # if max > 5:
        #     #print(info)
        #     #print(reward)
        #     done = True
        #print(info['lives'])


        #env.render()
        # if terminated or truncated:
        #     state = env.reset()
        #     xscrollLo0 = 0
    env.close()


if __name__ == "__main__":
    main()
