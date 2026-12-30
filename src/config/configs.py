from dataclasses import dataclass, field
from pathlib import Path
from config.constants import (
  BATCH_SIZE,
  CLIP_RANGE,
  END_ENT_BONUS_COEF,
  END_LEARNING_RATE,
  ENT_BONUS_COEF,
  GAE_LAMBDA,
  GAMMA,
  LEARNING_RATE,
  MAX_GRAD_NORM,
  NUM_ENVS,
  NUM_EPOCHS,
  NUM_ROLLOUTS,
  ROLLOUT_NUM_STEPS,
  STICKY_ACTION_PROB,
  VALUE_FUNC_COEF,
  VIDEO_FREQ,
)

@dataclass(frozen=True)
class EnvConfig:
  save_states: list[str]
  num_envs: int = NUM_ENVS
  video_freq: int = VIDEO_FREQ
  sticky_action_prob: float = STICKY_ACTION_PROB

@dataclass(frozen=True)
class PPOConfig:
  learning_rate: float = LEARNING_RATE
  end_learning_rate: float = END_LEARNING_RATE
  vf_coef: float = VALUE_FUNC_COEF
  ent_coef: float = ENT_BONUS_COEF
  end_ent_coef: float = END_ENT_BONUS_COEF
  clip_range: float = CLIP_RANGE
  max_grad_norm: float = MAX_GRAD_NORM

@dataclass(frozen=True)
class RolloutConfig:
  num_steps: int = ROLLOUT_NUM_STEPS
  gamma: float = GAMMA
  gae_lambda: float = GAE_LAMBDA

@dataclass(frozen=True)
class TrainConfig:
  env: EnvConfig
  ppo: PPOConfig = field(default_factory=PPOConfig)
  rollout: RolloutConfig = field(default_factory=RolloutConfig)
  num_rollouts: int = NUM_ROLLOUTS
  num_epochs: int = NUM_EPOCHS
  batch_size: int = BATCH_SIZE
  weights: Path | str | None = None
