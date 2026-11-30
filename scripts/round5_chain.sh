#!/bin/zsh
# Stand policy round 5 (G1-focused): teacher -> student -> switch_v8 -> stance + push checks
set -e
cd ~/Projects/omni-robot-standing-policy
R=g1fast,h1,asimov,g1fast,h1,g1fast,g1fast,asimov
.venv/bin/python -u train.py --resume runs/stand_teacher_v4_backup --priv --robot $R --envs 8 --randomize \
    --name stand_teacher_v5 --task recover6 --quiet-frac 0.6 --bad-start 0.5 --bad-wide-max 0.4 \
    --w-width 3.0 --w-toe 2.0 --yaw-still 1.5 --min-std 0.4 --action-limit 2.0 --steps 8000000 \
    --push-start 0.3 --push-end 0.6 --push-prob 0.01 | tee logs/runs_stand_teacher_v5.log
cp -R runs/stand_teacher_v5 runs/stand_teacher_v5_backup && chmod -R a-w runs/stand_teacher_v5_backup
.venv/bin/python -u rma_student.py --teacher runs/stand_teacher_v5_backup --name stand_student_v5 --robot $R \
    --envs 8 --steps 4000000 --beta-frac 0.5 --quiet-frac 0.5 --bad-start 0.5 --bad-wide-max 0.4 \
    --push-start 0.3 --push-end 0.6 | tee logs/runs_stand_student_v5.log
cp -R runs/stand_student_v5 runs/stand_student_v5_backup && chmod -R a-w runs/stand_student_v5_backup
mkdir -p runs/switch_v8
sed 's#stand_student_v4_backup#stand_student_v5_backup#' runs/switch_v7/config.json > runs/switch_v8/config.json
echo "=== evaluating"
.venv/bin/python stance_quality.py runs/switch_v7 runs/switch_v8 --episodes 10 --snap > evals/stance/switch7_vs_switch8.txt
for b in asimov g1 h1; do
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v8 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 > evals/stats/report_switch8_$b.txt
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v8 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 --vary 0.25 > evals/stats/report_switch8_${b}_varied25.txt
done
echo "=== all done"
