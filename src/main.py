from constants import NUM_ENVS, SAVE_STATE
from env.async_vector_mario import AsyncVectorMario
from models.actor_critic import ActorCritic
from tensorflow.random import categorical

def main():
  envs = AsyncVectorMario(SAVE_STATE, NUM_ENVS)
  model = ActorCritic(envs.single_action_space.n)
  observations, _ = envs.reset()

  for _ in range(10000):
    #actions = envs.action_space.sample()
    action_logits, values = model(observations)
    actions = categorical(action_logits, 1)

    observation, reward, terminated, truncated, info = envs.step(actions[0])
    if reward[0] > 0 or reward[0] < 0:
      print(reward)

  envs.close()
  print('Done')

if __name__ == "__main__":
  main()
