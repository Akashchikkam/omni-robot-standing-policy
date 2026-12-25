#!/bin/zsh
# Why do robots fall while stepping? One process per robot, live output.   scripts/why_fall.sh runs/X robot robot ...
cd "$(dirname "$0")/.."; S=${WHY:-why_fall}; r=$1; shift; : > logs/$S.log
echo "===== WHY FALL: $r on $* (~1-3 min) ====="
n=0; for b in "$@"; do n=$((n+1)); [ $n -gt 1 ] && [ $(((n-1)%4)) -eq 0 ] && wait     # 4 at a time: 8 GB of memory
  .venv/bin/python -u scripts/diag/$S.py $r ${=b//+/ } 2>&1 | grep --line-buffered -v -i "warn" | tee -a logs/$S.log & done; wait
echo "why done" | tee -a logs/$S.log
