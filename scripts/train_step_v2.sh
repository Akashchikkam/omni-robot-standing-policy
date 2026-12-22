#!/bin/zsh
# STEPPING IN PLACE v2 (§5.81), 1M steps, from runs/ppo_walk_v1_best (stands 53/55, never stepped).
# New vs v1: step reward v2 (guides knee + hip through the swing, charges weight left on the swing foot) and the support
# harness for EVERY robot, same strength. It fades by 0.2 only when a robot survives AND makes > 60 % of its steps.
# "steps NN%" in the output = steps really made / steps asked (foot off the floor by > 1 % of leg length).
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_step_v2}; STEPS=${2:-1000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING $STEPS steps (1M = ~15-20 min) ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
HARN=asimov:1,g1fast:1,h1:1,n1:1,apollo:1,h1_2:1,h2:1,adam_lite:1,proc:1
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-clock --step-only --std-reset 0.3 --walk-stand-p 0.3 \
  --harness $HARN --harness-step 0.2 \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v1_best \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
[ "$STEPS" -lt 1000000 ] && exit 0
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
R=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite
for h in 1 0; do
  echo "\n===== STEPPING TEST, policy alone, harness $h (0 = no support) ====="
  HARNESS=$h .venv/bin/python -u scripts/diag/walk_reward_breakdown.py runs/$NAME $R 0 --policy-only 2>&1 \
    | grep --line-buffered -v -i "warn\|std = " | tee -a logs/${NAME}_final.log
done
echo "\n===== STANDING TEST, no harness (3 starts x 11 robots) ====="
.venv/bin/python -u check_robots.py runs/$NAME --starts=3 2>&1 | grep --line-buffered -v Warn | tee -a logs/${NAME}_final.log
