from constants import NUM_ENVS, SAVE_STATE
from runners.trainer import Trainer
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
    help='Path or name of the save state',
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
    help='Number of parallel environments',
  )

  # 'evaluate' subcommand (only has common arguments).
  subparsers.add_parser(
    'evaluate',
    parents=[common_parser],
    help='Evaluate the model',
  )

  args = parser.parse_args()

  if args.mode == 'train':
    print(f'Starting training with {args.num_envs} environment(s)...')

    trainer = Trainer(args.save_state, args.num_envs)
    trainer.train()
  elif args.mode == 'evaluate':
    print('Starting evaluation (stub)...')

if __name__ == '__main__':
  main()
