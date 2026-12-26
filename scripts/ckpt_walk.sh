#!/bin/zsh
# Walking of several checkpoints side by side.   scripts/ckpt_walk.sh robots policy_folder policy_folder ...
cd "$(dirname "$0")/.."; r=$1; shift; : > logs/ckpt_walk.log
n=0; for c in "$@"; do n=$((n+1)); [ $n -gt 1 ] && [ $(((n-1)%4)) -eq 0 ] && wait     # 4 at a time: 8 GB of memory
  .venv/bin/python -u scripts/diag/ckpt_walk.py $c $r 2>&1 | grep --line-buffered -v -i "warn" | tee -a logs/ckpt_walk.log & done; wait
echo "ckpt done" | tee -a logs/ckpt_walk.log
