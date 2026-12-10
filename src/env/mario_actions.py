from gymnasium import ActionWrapper, Env, spaces
import numpy as np

MARIO_COMPOUND_ACTIONS = [
    [],                   # 0: NOOP
    ['RIGHT'],            # 1: walk right
    ['RIGHT', 'B'],       # 2: run right
    ['RIGHT', 'A'],       # 3: jump right
    ['RIGHT', 'B', 'A'],  # 4: run-jump right
    ['A'],                # 5: jump in place
    ['LEFT'],             # 6: walk left
    ['LEFT', 'B'],        # 7: run left
    ['LEFT', 'A'],        # 8: jump left
    ['LEFT', 'B', 'A'],   # 9: run-jump left
    ['DOWN'],             # 10: crouch / pipe
]

class MarioActions(ActionWrapper):
  def __init__(self, env: Env, combos=MARIO_COMPOUND_ACTIONS):
    super().__init__(env)
    self.action_space = spaces.Discrete(len(combos))

    # NES buttons by name:
    # ['B', None, 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A']
    buttons = list(env.unwrapped.buttons) # type: ignore

    # Convert the combos to masks of 0s and 1s. env.step takes a mask, e.g.
    # [1, 0, 0, 0, 0, 0, 0, 1, 0] to run right.
    self.combos = []
    for combo in combos:
      mask = np.zeros(len(buttons), dtype=np.int8)

      for button in combo:
        mask[buttons.index(button)] = 1

      self.combos.append(mask)

  """
  Given an action index, return the combo mask.
  """
  def action(self, action: int) -> np.ndarray:
    return self.combos[action]
