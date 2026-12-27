#!/bin/zsh
# Compare checkpoints of a walking run on 7 robots, 4 at a time: plain walking (3 starts x 2 speeds) and shoves of 0.5 m/s while walking (12 per robot).
#   scripts/diag/walk_ckpts.sh out.txt runs/A runs/B ...
cd "$(dirname "$0")/../.."
OUT=$1; shift; : > $OUT
for p in $@; do for r in h2 h1_2 g1fast asimov n1 r1 t1; do echo "$p $r"; done; done | xargs -P 4 -L 1 zsh -c '
  { .venv/bin/python -u scripts/diag/verify_walk.py $1 $2 3; SPEEDS=0.5 .venv/bin/python -u scripts/diag/walk_shove.py $1 $2 3 | grep "m/s:"; } 2>&1 | sed "s#^#${1#runs/}  #" | cut -c1-330' x | tee -a $OUT
echo "ALL FINISHED"
