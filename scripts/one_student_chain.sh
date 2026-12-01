#!/bin/zsh
# After the varied-body teachers: merge them into ONE policy, then the exam (unseen robots + usual checks)
set -e
cd ~/Projects/omni-robot-standing-policy
while pgrep -f "train.py" >/dev/null || [ ! -d runs/stand_teacher_v8_backup ]; do sleep 30; done
.venv/bin/python -u one_student.py --recover runs/teacher_v10_backup --stand runs/stand_teacher_v8_backup \
    --name one_student_v1 --variants 16 --steps 8000000 | tee logs/runs_one_student_v1.log
cp -R runs/one_student_v1 runs/one_student_v1_backup && chmod -R a-w runs/one_student_v1_backup
echo "=== exam"
mkdir -p evals/one_policy
.venv/bin/python stance_quality.py runs/switch_v6_db3i runs/one_student_v1_backup --robots asimov g1 h1 h1_2 h2 r1 --episodes 10 > evals/one_policy/stance.txt
.venv/bin/python step_back_test.py runs/switch_v6_db3i runs/one_student_v1_backup --episodes 10 > evals/one_policy/step_back.txt
for b in h1_2 h2 r1 asimov g1 h1; do
  .venv/bin/python eval_stats.py runs/switch_v6_db3i runs/one_student_v1_backup --robot $b --episodes 50 --pushes 0.6 1.0 1.4 > evals/one_policy/pushes_$b.txt
done
echo "=== all done"
