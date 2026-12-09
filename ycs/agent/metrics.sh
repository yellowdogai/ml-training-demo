#!/bin/sh
# yd-training, in the YCS cluster: the agent's metrics script, mounted over its own.
#
# The agent runs this every 15 seconds, in a pool with metrics on, and sends each
# "<name> <value>" line it prints to YellowDog. Its own script measures the pod it
# runs in, on a small CPU node; the training is in the task's pods, on GPU nodes. So
# this reports theirs: pod-run keeps each pod's latest readings, which the pod prints
# to its log, in a file per rank. Rank 0's go under the usual names, the same as a
# VM's; the other ranks' with rank<N>- in front, which node_metrics.py splits apart.
# Between tasks it prints nothing.
DIR="${YD_METRICS_DIR:-/data/metrics}"
[ -d "$DIR" ] || exit 0
# Readings from a pod that has stopped reporting (over a minute old) are left out.
find "$DIR" -maxdepth 1 -name 'rank*' -newermt '60 seconds ago' 2>/dev/null | sort | while read -r file; do
  rank="${file##*/rank}"
  case "$rank" in ''|*[!0-9]*) continue ;; esac
  if [ "$rank" = 0 ]; then prefix=""; else prefix="rank$rank-"; fi
  # Only "<name> <number>" lines, whatever the pod printed.
  grep -E '^[a-z0-9_-]{1,50} -?[0-9]+(\.[0-9]+)?$' "$file" | sed "s/^/$prefix/"
done
exit 0
