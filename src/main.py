from config.constants import (
  END_ENT_BONUS_COEF,
  END_LEARNING_RATE,
  ENT_BONUS_COEF,
  GAE_LAMBDA,
  GAMMA,
  LEARNING_RATE,
  MAX_GRAD_NORM,
  NUM_ENVS,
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
    help='Name(s) of the level save state(s), comma delimited (default: %(default)s)',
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
    help='Entropy bonus coefficent (default: %(default)s). Controls exploration.',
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
    help='Discount factor: how much to favor future rewards (default: %(default)s).',
  )
  train_parser.add_argument(
    '--gae-lambda',
    type=float,
    default=GAE_LAMBDA,
    help='General advantage estimation smoothing factor for bias-variance tradeoff (default: %(default)s).',
  )
  train_parser.add_argument(
    '--sticky-action-prob',
    type=float,
    default=STICKY_ACTION_PROB,
    help='Probability of repeating the last action for stochasticity (default: %(default)s).',
  )
  train_parser.add_argument(
    '--weights',
    type=str,
    required=False,
    help="Path to a Keras save file."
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
      f'Weights: {args.weights}\n'
    )

    trainer = Trainer(
      args.save_states.split(','),
      args.num_envs,
      args.num_rollouts,
      args.rollout_num_steps,
      args.video_freq,
      args.learning_rate,
      args.end_learning_rate,
      args.value_func_coef,
      args.ent_bonus_coef,
      args.end_ent_bonus_coef,
      args.max_grad_norm,
      args.gamma,
      args.gae_lambda,
      args.sticky_action_prob,
      .2, # TODO
      4, # TODO
      512, # TODO
      args.weights,
    )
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
