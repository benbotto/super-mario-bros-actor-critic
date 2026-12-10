#!/bin/bash

case "$1" in
  --watch|-w)
    # Remove -w.
    shift
    docker compose run --rm -it --entrypoint="watchfiles" \
      super-mario-bros-actor-critic "python src/main.py train $*" src/
    ;;
  --test|-t)
    shift
    docker compose run --rm -it --entrypoint="pytest" \
      super-mario-bros-actor-critic $@
    ;;
  *)
    docker compose run --rm -it --entrypoint="" \
      super-mario-bros-actor-critic bash
    ;;
esac
