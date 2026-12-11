from constants import NUM_ENVS, NUM_ROLLOUTS, ROLLOUT_NUM_STEPS, SAVE_STATE
from runners import Trainer
import argparse

def main():
  parser = argparse.ArgumentParser(description='Run model pipeline.')

  subparsers = parser.add_subparsers(
    dest='mode',
    required=True,
    help='Action to perform: train or evaluate',
  )

  # Parent parser for arguments shared across both modes
  common_parser = argparse.ArgumentParser(add_help=False)
  common_parser.add_argument(
    '--save-state',
    type=str,
    default=SAVE_STATE,
    help='Path or name of the save state (default: %(default)s)',
  )

  # 'train' subcommand (includes --num-envs).
  train_parser = subparsers.add_parser(
    'train',
    parents=[common_parser],
    help='Train the model',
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

  # 'evaluate' subcommand (only has common arguments).
  subparsers.add_parser(
    'evaluate',
    parents=[common_parser],
    help='Evaluate the model',
  )

  args = parser.parse_args()

  if args.mode == 'train':
    print('\nStarting training.')
    print(f'Envs: {args.num_envs} ' +
      f'Rollouts: {args.num_rollouts} ' +
      f'Rollout steps: {args.rollout_num_steps}'
      '\n'
    )

    trainer = Trainer(
      args.save_state,
      args.num_envs,
      args.num_rollouts,
      args.rollout_num_steps,
    )
    trainer.train()
  elif args.mode == 'evaluate':
    print('Starting evaluation (stub)...')

if __name__ == '__main__':
  main()
