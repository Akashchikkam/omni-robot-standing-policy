#!/bin/zsh
# Stand policy round 6: from round 3's teacher (switch_v6 line), twist/width/toe weights x2,
# then student -> switch_v9 (debounced switch) -> stance + push checks
set -e
cd ~/Projects/omni-robot-standing-policy
while pgrep -f eval_stats.py >/dev/null; do sleep 20; done     # let the running push tests finish first
R=g1fast,h1,asimov,g1fast,h1,g1fast,h1,asimov
.venv/bin/python -u train.py --resume runs/stand_teacher_v3_backup --priv --robot $R --envs 8 --randomize \
    --name stand_teacher_v6 --task recover6 --quiet-frac 0.6 --bad-start 0.5 --bad-wide-max 0.4 \
    --w-width 2.0 --w-toe 2.0 --w-twist 2.0 --min-std 0.4 --action-limit 2.0 --steps 8000000 \
    --push-start 0.3 --push-end 0.6 --push-prob 0.01 | tee logs/runs_stand_teacher_v6.log
cp -R runs/stand_teacher_v6 runs/stand_teacher_v6_backup && chmod -R a-w runs/stand_teacher_v6_backup
.venv/bin/python -u rma_student.py --teacher runs/stand_teacher_v6_backup --name stand_student_v6 --robot $R \
    --envs 8 --steps 4000000 --beta-frac 0.5 --quiet-frac 0.5 --bad-start 0.5 --bad-wide-max 0.4 \
    --push-start 0.3 --push-end 0.6 | tee logs/runs_stand_student_v6.log
cp -R runs/stand_student_v6 runs/stand_student_v6_backup && chmod -R a-w runs/stand_student_v6_backup
mkdir -p runs/switch_v9
sed 's#stand_student_v3_backup#stand_student_v6_backup#' runs/switch_v6_db3/config.json > runs/switch_v9/config.json
echo "=== evaluating"
.venv/bin/python stance_quality.py runs/switch_v6_db3 runs/switch_v9 --episodes 10 --snap > evals/stance/switch6db3_vs_switch9.txt
for b in asimov g1 h1; do
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v9 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 > evals/stats/report_switch9_$b.txt
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v9 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 --vary 0.25 > evals/stats/report_switch9_${b}_varied25.txt
done
echo "=== all done"
