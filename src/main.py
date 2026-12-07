from constants import SAVE_STATE, NUM_ENVS
from env.async_vector_mario import AsyncVectorMario

def main():
  env = AsyncVectorMario(SAVE_STATE, NUM_ENVS)
  env.reset()

  for _ in range(10000):
    actions = env.action_space.sample()
    env.step(actions)

  env.close()

if __name__ == "__main__":
  main()
