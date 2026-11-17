#!/bin/bash
# Start a queue runner (scripts/run_queue.sh) for every GPU in CADO_GPUS (default: 0) that has none yet.
#   CADO_GPUS="0 1 2 3" scripts/ensure_runners.sh
cd "$(dirname "$0")/.."
CADO=$(pwd)
for g in ${CADO_GPUS:-0}; do
  if ! pgrep -u "$(id -u)" -f "[r]un_queue.sh $g " > /dev/null; then
    setsid -f scripts/run_queue.sh "$g" "$CADO/queue" 60 > /dev/null 2>&1 < /dev/null
    echo "started runner for GPU $g"
  fi
done
