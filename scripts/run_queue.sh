#!/bin/bash
# GPU job runner: runs the job scripts in <queue-dir>/pending one at a time on one GPU.
#
# Usage: run_queue.sh <gpu> <queue-dir> [idle-minutes]
#
# A job is a bash script written by scripts/make_job.py or scripts/queue_final.py. Several runners (one per GPU)
# may share a queue directory; a job is claimed by an atomic mv. Finished jobs move to done/ or failed/, and their
# output goes to logs/. The runner exits after [idle-minutes] (default 60) without a pending job.
GPU=$1; Q=$2; IDLE_MIN=${3:-60}
LOG="$Q/runner_gpu$GPU.log"
mkdir -p "$Q"/{pending,running,done,failed,logs}
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "runner start (pid $$) on GPU $GPU"
last_job=$(date +%s)
while true; do
  job=$(ls "$Q/pending" 2>/dev/null | sort | head -1)
  if [ -z "$job" ]; then
    [ $(( $(date +%s) - last_job )) -ge $(( IDLE_MIN * 60 )) ] && break
    sleep 15; continue
  fi
  mv "$Q/pending/$job" "$Q/running/$job" 2>/dev/null || continue   # another runner took it
  say "start $job"
  start=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU bash "$Q/running/$job" > "$Q/logs/${job%.sh}.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then mv "$Q/running/$job" "$Q/done/$job"; else mv "$Q/running/$job" "$Q/failed/$job"; fi
  say "end $job rc=$rc $(( $(date +%s) - start ))s"
  last_job=$(date +%s)
done
say "queue idle for $IDLE_MIN min; exiting"
