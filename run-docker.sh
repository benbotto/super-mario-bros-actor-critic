#!/bin/bash

case "$1" in
  -watch|-w)
    docker compose run --rm -it --entrypoint="watchfiles" \
      super-mario-bros-actor-critic "python src/main.py train" src/
    ;;
  *)
    docker compose run --rm -it --entrypoint="" \
      super-mario-bros-actor-critic bash
    ;;
esac
