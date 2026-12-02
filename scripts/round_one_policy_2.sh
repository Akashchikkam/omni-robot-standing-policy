#!/bin/zsh
# A: one_student_v2 (episodes start in STAND mode) -> exam incl. H1-2 with correct feet
# B: per-motor weak/strong body variants -> teacher_v11, stand_teacher_v9 -> one_student_v3 -> exam incl. H2
set -e
cd ~/Projects/omni-robot-standing-policy
R=g1fast,h1,asimov,g1fast,h1,g1fast,h1,asimov
exam() {   # $1 = run name, $2 = out dir
  mkdir -p $2
  .venv/bin/python stance_quality.py runs/switch_v6_db3i runs/$1 --robots asimov g1 h1 r1 h1_2 h2 --episodes 10 > $2/stance.txt
  .venv/bin/python step_back_test.py runs/one_student_v1_backup runs/$1 --episodes 10 > $2/step_back.txt
  for b in r1 h1_2 h2 asimov g1 h1; do
    .venv/bin/python eval_stats.py runs/switch_v6_db3i runs/$1 --robot $b --episodes 50 --pushes 0.6 1.0 1.4 > $2/pushes_$b.txt
  done
}
.venv/bin/python -u one_student.py --recover runs/teacher_v10_backup --stand runs/stand_teacher_v8_backup \
    --init runs/one_student_v1_backup --name one_student_v2 --variants 16 --steps 6000000 | tee logs/runs_one_student_v2.log
cp -R runs/one_student_v2 runs/one_student_v2_backup && chmod -R a-w runs/one_student_v2_backup
echo "=== exam A"; exam one_student_v2_backup evals/one_policy_v2
.venv/bin/python -u train.py --resume runs/teacher_v10_backup --priv --robot $R --envs 8 --randomize --variants 16 --variant-joints \
    --name teacher_v11 --task recover --action-limit 2.0 --steps 8000000 \
    --push-start 1.0 --push-end 1.6 --push-prob 0.01 | tee logs/runs_teacher_v11.log
cp -R runs/teacher_v11 runs/teacher_v11_backup && chmod -R a-w runs/teacher_v11_backup
.venv/bin/python -u train.py --resume runs/stand_teacher_v8_backup --priv --robot $R --envs 8 --randomize --variants 16 --variant-joints \
    --name stand_teacher_v9 --task recover7 --quiet-frac 0.6 --bad-start 0.5 --bad-wide-max 0.4 --bad-flat \
    --w-width 2.0 --w-toe 2.0 --w-twist 2.0 --min-std 0.4 --action-limit 2.0 --steps 8000000 \
    --push-start 0.3 --push-end 0.6 --push-prob 0.01 | tee logs/runs_stand_teacher_v9.log
cp -R runs/stand_teacher_v9 runs/stand_teacher_v9_backup && chmod -R a-w runs/stand_teacher_v9_backup
.venv/bin/python -u one_student.py --recover runs/teacher_v11_backup --stand runs/stand_teacher_v9_backup \
    --init runs/one_student_v2_backup --name one_student_v3 --variants 16 --variant-joints --steps 6000000 | tee logs/runs_one_student_v3.log
cp -R runs/one_student_v3 runs/one_student_v3_backup && chmod -R a-w runs/one_student_v3_backup
echo "=== exam B"; exam one_student_v3_backup evals/one_policy_v3
echo "=== all done"
