#!/bin/zsh
# WALKING v4 (§5.98), the long run: 20M steps (~6 h), from runs/ppo_walk_v3. New vs v3:
# --speed-line       speed pay = share of the asked speed reached; before, it paid almost nothing until a robot was already close to it
# Speeds up to 0.10 at the start, 0.16 after 10M. A checkpoint every 1M steps. To stop early: Ctrl-C (the checkpoints stay).
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_walk_v4}; STEPS=${2:-20000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
echo "===== TRAINING $STEPS steps (20M = ~6 h). First ~1 min: loading bodies, no output ====="
ST=$(cat ideal_stance_8.json)
B=asimov,n1,proc
CALM=asimov:99:5,n1:99:5,proc:99:5
HARN=asimov:0.1,n1:0.2,proc:0.4
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-clock --walk-table --speed-line --walk-ramp 0.5:0.8 --walk-ramp-steps 10000000 --step-motion --weight-first --own-shift --shift-roll --wait-free --fall-pen-step 10 \
  --stand-keep 2 --stand-from runs/ppo_walk_v1_best --std-reset 0.2 --walk-stand-p 0.3 \
  --land-wide 0.75 --harness $HARN --harness-step 0.15 --harness-gentle \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v3 \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 1000000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.4 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
echo "\n===== TESTS (~3 min): walking with no support at speeds 0 / 0.05 / 0.1, then standing + stepping in place ====="
for t in "walk_exam asimov,n1,g1fast" "walk_exam t1,r1,op3" "walk_exam h1,apollo,h1_2" "step_exam asimov,g1fast,h1,n1" "step_exam apollo,h1_2,h2,adam_lite" "step_exam r1,t1,op3"; do
  i=$((${i:-0}+1)); .venv/bin/python -u scripts/diag/${t% *}.py runs/$NAME ${t#* } 2>&1 | grep --line-buffered -v -i warn | tee logs/${NAME}_test$i.log &
  [ $((i%3)) -eq 0 ] && wait
done; wait
cat logs/${NAME}_test[1-6].log > logs/${NAME}_final.log; rm logs/${NAME}_test[1-6].log
.venv/bin/python -u check_robots.py runs/$NAME --starts=3 2>&1 | grep --line-buffered -v Warn | tee -a logs/${NAME}_final.log
echo "===== ALL DONE ====="
