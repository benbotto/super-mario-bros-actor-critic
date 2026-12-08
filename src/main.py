from agents.actor_critic_agent import ActorCriticAgent
from constants import NUM_ENVS, OBS_SHAPE, ROLLOUT_NUM_STEPS, SAVE_STATE
from env.async_vector_mario import AsyncVectorMario
from models.actor_critic_network import ActorCriticNetwork

def main():
  envs = AsyncVectorMario(SAVE_STATE, NUM_ENVS)
  model = ActorCriticNetwork(envs.single_action_space.n)
  agent = ActorCriticAgent(model)
  observations, _ = envs.reset()

  #print(observations.shape)

  for _ in range(ROLLOUT_NUM_STEPS):
    #actions = envs.action_space.sample()
    actions, log_probs, values = agent.act(observations)
    # print(actions)

    observations, rewards, terminateds, truncateds, infos = envs.step(actions)
    # if rewards[0] > 0 or rewards[0] < 0:
    #   print(rewards)

  envs.close()
  print('Done')

if __name__ == "__main__":
  main()
