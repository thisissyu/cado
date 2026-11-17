#!/bin/bash
# Run a long command detached from the ssh session, with the GPT key read from stdin (never from argv or files).
#   printf "%s\n" "$KEY" | ssh host "cd cado && scripts/bg.sh LOG CMD..."
LOG=$1; shift
IFS= read -r CAUSAL_AGENT_API_KEY; export CAUSAL_AGENT_API_KEY
setsid -f bash -c "$*" > "$LOG" 2>&1 < /dev/null
echo "started: $*"
