#!/bin/zsh
# Exam with NO support (stand 10 s, step 10 s; 5 starts x 11 robots) for several policies at once, one line per robot.
#   scripts/exam_steps.sh runs/A runs/B ...
cd "$(dirname "$0")/.."
echo "===== EXAM, no support: $# policies, 11 robots, 5 starts each (~2-4 min) ====="
: > logs/exam_steps.log
for r in "$@"; do .venv/bin/python -u scripts/diag/step_exam.py $r 2>&1 | grep --line-buffered -v -i warn | tee -a logs/exam_steps.log & done; wait
echo "\n===== RESULT ====="; grep TOTAL logs/exam_steps.log | sort; echo "exam done" | tee -a logs/exam_steps.log
