#!/bin/zsh
# Stand policy round 7: corrective step (recover7), from round 6's teacher, flat wide starts
# -> student -> switch_v10 (debounced, instant speed) -> stance, step-back and push checks
set -e
cd ~/Projects/omni-robot-standing-policy
R=g1fast,h1,asimov,g1fast,h1,g1fast,h1,asimov
.venv/bin/python -u train.py --resume runs/stand_teacher_v6_backup --priv --robot $R --envs 8 --randomize \
    --name stand_teacher_v7 --task recover7 --quiet-frac 0.6 --bad-start 0.5 --bad-wide-max 0.4 --bad-flat \
    --w-width 2.0 --w-toe 2.0 --w-twist 2.0 --min-std 0.4 --action-limit 2.0 --steps 8000000 \
    --push-start 0.3 --push-end 0.6 --push-prob 0.01 | tee logs/runs_stand_teacher_v7.log
cp -R runs/stand_teacher_v7 runs/stand_teacher_v7_backup && chmod -R a-w runs/stand_teacher_v7_backup
.venv/bin/python -u rma_student.py --teacher runs/stand_teacher_v7_backup --name stand_student_v7 --robot $R \
    --envs 8 --steps 4000000 --beta-frac 0.5 --quiet-frac 0.5 --bad-start 0.5 --bad-wide-max 0.4 --bad-flat \
    --push-start 0.3 --push-end 0.6 | tee logs/runs_stand_student_v7.log
cp -R runs/stand_student_v7 runs/stand_student_v7_backup && chmod -R a-w runs/stand_student_v7_backup
mkdir -p runs/switch_v10
sed 's#stand_student_v3_backup#stand_student_v7_backup#' runs/switch_v6_db3i/config.json > runs/switch_v10/config.json
echo "=== evaluating"
.venv/bin/python step_back_test.py runs/switch_v6_db3i runs/switch_v10 runs/stand_student_v7_backup runs/stand_teacher_v7_backup --episodes 10 > evals/stance/step_back_round7.txt
.venv/bin/python stance_quality.py runs/switch_v6_db3i runs/switch_v10 --episodes 10 --snap > evals/stance/switch6db3i_vs_switch10.txt
for b in asimov g1 h1; do
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v10 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 > evals/stats/report_switch10_$b.txt
  .venv/bin/python eval_stats.py runs/student_v3_backup runs/switch_v10 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 1.6 --vary 0.25 > evals/stats/report_switch10_${b}_varied25.txt
done
echo "=== all done"
