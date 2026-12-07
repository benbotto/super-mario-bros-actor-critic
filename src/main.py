from constants import SAVE_STATE, NUM_ENVS
from env.mario import Mario

def main():
  env = Mario(SAVE_STATE, NUM_ENVS)
  env.reset()

  for _ in range(10000):
    actions = env.action_space.sample()
    env.step(actions)

  env.close()

if __name__ == "__main__":
  main()
