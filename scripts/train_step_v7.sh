#!/bin/zsh
# STEPPING IN PLACE v7 (§5.93), 2M steps, from runs/ppo_step_v5. New vs v6:
# --shift-roll       the step table also does "body sideways over the standing foot" (hip + ankle roll until the balance is there)
# --wait-free        waiting earns only the shift's progress, for half a stride;  --fall-pen-step 10: a failed try costs little
# --stand-from       the standing guard copies ppo_walk_v1_best. Harness starts at 0.7 for every robot.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_step_v7}; STEPS=${2:-2000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING $STEPS steps (2M = ~30-35 min). First ~1 min: loading bodies, no output ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:99:5,g1fast:99:5,h1:99:5,n1:99:5,apollo:99:5,h1_2:99:5,h2:99:5,adam_lite:99:5,proc:99:5
HARN=asimov:0.7,g1fast:0.7,h1:0.7,n1:0.7,apollo:0.7,h1_2:0.7,h2:0.7,adam_lite:0.7,proc:0.7
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-clock --step-only --step-motion --weight-first --own-shift --shift-roll --wait-free --fall-pen-step 10 \
  --stand-keep 2 --stand-from runs/ppo_walk_v1_best --std-reset 0.2 --walk-stand-p 0.3 \
  --harness $HARN --harness-step 0.15 \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_step_v5 \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
echo "\n===== TESTS (~3 min): stepping with / without harness, the no-support exam, then standing ====="
i=0; for r in asimov,g1fast,h1 n1,apollo,h1_2 h2,adam_lite; do
  i=$((i+1)); .venv/bin/python -u scripts/diag/step_table_check.py runs/$NAME $r 2>&1 | grep -v -i warn > logs/${NAME}_test$i.log &
done; wait
cat logs/${NAME}_test[123].log | grep "policy on" | tee logs/${NAME}_final.log; rm logs/${NAME}_test[123].log
i=0; for r in asimov,g1fast,h1,n1 apollo,h1_2,h2,adam_lite r1,t1,op3; do
  i=$((i+1)); .venv/bin/python -u scripts/diag/step_exam.py runs/$NAME $r 2>&1 | grep --line-buffered -v -i warn | tee logs/${NAME}_exam$i.log &
done; wait
cat logs/${NAME}_exam[123].log >> logs/${NAME}_final.log; rm logs/${NAME}_exam[123].log
.venv/bin/python -u check_robots.py runs/$NAME --starts=3 2>&1 | grep --line-buffered -v Warn | tee -a logs/${NAME}_final.log
echo "===== ALL DONE ====="
