from config.configs import EnvConfig, PPOConfig, RolloutConfig, TrainConfig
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
from runners import Evaluator, Trainer
import argparse

def main():
  parser = argparse.ArgumentParser(description='Run model pipeline.')

  subparsers = parser.add_subparsers(
    dest='mode',
    required=True,
    help='Action to perform: train or evaluate',
  )

  # Parent parser for arguments shared across both modes.
  common_parser = argparse.ArgumentParser(add_help=False)

  # 'train' subcommand (includes --num-envs).
  train_parser = subparsers.add_parser(
    'train',
    parents=[common_parser],
    help='Train the model',
  )
  train_parser.add_argument(
    '--save-states',
    type=str,
    required=True,
    help='Name(s) of the level save state(s), comma delimited ' +
      '(default: %(default)s)',
  )
  train_parser.add_argument(
    '--num-envs',
    type=int,
    default=NUM_ENVS,
    help='Number of parallel environments (default: %(default)s)',
  )
  train_parser.add_argument(
    '--num-rollouts',
    type=int,
    default=NUM_ROLLOUTS,
    help='Number of rollouts (network updates) to run (default: %(default)s)',
  )
  train_parser.add_argument(
    '--rollout-num-steps',
    type=int,
    default=ROLLOUT_NUM_STEPS,
    help='Number of steps per rollout (default: %(default)s)',
  )
  train_parser.add_argument(
    '--video-freq',
    type=int,
    default=VIDEO_FREQ,
    help='Video record frequency, in episodes (default: %(default)s).',
  )
  train_parser.add_argument(
    '--learning-rate',
    type=float,
    default=LEARNING_RATE,
    help='Learning rate for the Adam optimizer (default: %(default)s)',
  )
  train_parser.add_argument(
    '--end-learning-rate',
    type=float,
    default=END_LEARNING_RATE,
    help='Final learning rate for the Adam optimizer (default: %(default)s)',
  )
  train_parser.add_argument(
    '--value-func-coef',
    type=float,
    default=VALUE_FUNC_COEF,
    help='Value function coefficent (default: %(default)s). Balance ' +
      'value_loss network update strength relative to policy_loss.',
  )
  train_parser.add_argument(
    '--ent-bonus-coef',
    type=float,
    default=ENT_BONUS_COEF,
    help='Entropy bonus coefficent (default: %(default)s). Controls ' +
      'exploration.',
  )
  train_parser.add_argument(
    '--end-ent-bonus-coef',
    type=float,
    default=END_ENT_BONUS_COEF,
    help='End entropy bonus coefficent (default: %(default)s).',
  )
  train_parser.add_argument(
    '--max-grad-norm',
    type=float,
    default=MAX_GRAD_NORM,
    help='Max gradient norm (default: %(default)s).',
  )
  train_parser.add_argument(
    '--gamma',
    type=float,
    default=GAMMA,
    help='Discount factor: how much to favor future rewards ' +
      '(default: %(default)s).',
  )
  train_parser.add_argument(
    '--gae-lambda',
    type=float,
    default=GAE_LAMBDA,
    help='General advantage estimation smoothing factor for bias-variance ' +
      'tradeoff (default: %(default)s).',
  )
  train_parser.add_argument(
    '--sticky-action-prob',
    type=float,
    default=STICKY_ACTION_PROB,
    help='Probability of repeating the last action for stochasticity ' +
      '(default: %(default)s).',
  )
  train_parser.add_argument(
    '--weights',
    type=str,
    required=False,
    help="Path to a Keras save file."
  )
  train_parser.add_argument(
    '--clip-range',
    type=float,
    default=CLIP_RANGE,
    help='For clipped surrogates. Epsilon in the PPO clipped policy loss ' +
      'formula (default: %(default)s).',
  )
  train_parser.add_argument(
    '--num-epochs',
    type=int,
    default=NUM_EPOCHS,
    help='Number of epochs to train at the end of each rollout ' +
      '(default: %(default)s).',
  )
  train_parser.add_argument(
    '--batch-size',
    type=int,
    default=BATCH_SIZE,
    help='Number of samples in each training batch (default: %(default)s).',
  )

  # 'evaluate' subcommand (only has common arguments).
  eval_parser = subparsers.add_parser(
    'evaluate',
    parents=[common_parser],
    help='Evaluate the model',
  )
  eval_parser.add_argument(
    '--save-state',
    type=str,
    required=True,
    help='Name of the level save state (default: %(default)s)',
  )
  eval_parser.add_argument(
    '--weights',
    type=str,
    required=True,
    help="Path to a Keras save file."
  )

  args = parser.parse_args()

  if args.mode == 'train':
    print('\nStarting training.')
    print(f'Envs: {args.num_envs}\n' +
      f'Save states: {args.save_states}\n' +
      f'Rollouts: {args.num_rollouts}\n' +
      f'Rollout steps: {args.rollout_num_steps}\n' +
      f'Video record frequency: {args.video_freq}\n' +
      f'Learning rate: {args.learning_rate}\n' +
      f'End learning rate: {args.end_learning_rate}\n' +
      f'Value function coefficient: {args.value_func_coef}\n' +
      f'Entropy bonus coefficient: {args.ent_bonus_coef}\n' +
      f'End entropy bonus coefficient: {args.end_ent_bonus_coef}\n' +
      f'Max gradient norm: {args.max_grad_norm}\n' +
      f'Gamma: {args.gamma}\n' +
      f'GAE Lambda: {args.gae_lambda}\n'
      f'Sticky action probability: {args.sticky_action_prob}\n' +
      f'Weights: {args.weights}\n' + \
      f'Clip range: {args.clip_range}\n' +
      f'Number of epochs: {args.num_epochs}\n'
      f'Training batch size: {args.batch_size}\n'
    )

    config = TrainConfig(
      env=EnvConfig(
        save_states=args.save_states.split(','),
        num_envs=args.num_envs,
        video_freq=args.video_freq,
        sticky_action_prob=args.sticky_action_prob,
      ),
      ppo=PPOConfig(
        learning_rate=args.learning_rate,
        end_learning_rate=args.end_learning_rate,
        vf_coef=args.value_func_coef,
        ent_coef=args.ent_bonus_coef,
        end_ent_coef=args.end_ent_bonus_coef,
        clip_range=args.clip_range,
        max_grad_norm=args.max_grad_norm,
      ),
      rollout=RolloutConfig(
        num_steps=args.rollout_num_steps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
      ),
      num_rollouts=args.num_rollouts,
      num_epochs=args.num_epochs,
      batch_size=args.batch_size,
      weights=args.weights,
    )

    trainer = Trainer(config)
    trainer.train()
  elif args.mode == 'evaluate':
    print('\nStarting evaluation.')
    print(
      f'Save state: {args.save_state}\n' +
      f'Weights: {args.weights}\n'
    )

    evaluator = Evaluator(args.save_state, args.weights)
    evaluator.evaluate()

if __name__ == '__main__':
  main()
