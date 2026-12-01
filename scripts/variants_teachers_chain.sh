#!/bin/zsh
# Body diversity: retrain both teachers on 16 procedurally varied copies of each training robot
# (H1-2 / H2 / R1 stay unseen). Then the hold-out exam is run on the merged student (separate step).
set -e
cd ~/Projects/omni-robot-standing-policy
R=g1fast,h1,asimov,g1fast,h1,g1fast,h1,asimov
.venv/bin/python -u train.py --resume runs/teacher_v3_backup --priv --robot $R --envs 8 --randomize --variants 16 \
    --name teacher_v10 --task recover --action-limit 2.0 --steps 12000000 \
    --push-start 0.6 --push-end 1.6 --push-prob 0.01 | tee logs/runs_teacher_v10.log
cp -R runs/teacher_v10 runs/teacher_v10_backup && chmod -R a-w runs/teacher_v10_backup
.venv/bin/python -u train.py --resume runs/stand_teacher_v7_backup --priv --robot $R --envs 8 --randomize --variants 16 \
    --name stand_teacher_v8 --task recover7 --quiet-frac 0.6 --bad-start 0.5 --bad-wide-max 0.4 --bad-flat \
    --w-width 2.0 --w-toe 2.0 --w-twist 2.0 --min-std 0.4 --action-limit 2.0 --steps 10000000 \
    --push-start 0.3 --push-end 0.6 --push-prob 0.01 | tee logs/runs_stand_teacher_v8.log
cp -R runs/stand_teacher_v8 runs/stand_teacher_v8_backup && chmod -R a-w runs/stand_teacher_v8_backup
echo "=== teachers done"
