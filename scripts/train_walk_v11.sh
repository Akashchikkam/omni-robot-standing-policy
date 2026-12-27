#!/bin/zsh
# WALKING v11 (§5.111), WALK BACK, 2M (~40 min), from runs/ppo_walk_v10. New vs v10 (which crept forward whatever was asked):
#  - speed pay also when the asked speed is 0 (step on the spot), and it keeps falling below 0 when the robot moves the wrong way (it was a flat 0 there)
#  - 40 % of the walking commands go backward (v10: 25 %)
# Support as v10 ended. Same rule for every robot. A checkpoint every 0.5M; Ctrl-C keeps them.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_walk_v11}; STEPS=${2:-2000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING $STEPS steps (2M = ~40 min). First ~1 min: loading bodies, no output ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:3:4,g1fast:3:4,h1:3:4,n1:3:4,apollo:3:4,h1_2:3:4,h2:3:4,adam_lite:3:4,proc:3:4
HARN=asimov:0.0,n1:0.0,h1_2:0.05,g1fast:0.05,h1:0.4,apollo:0.7,h2:0.0,adam_lite:0.15,proc:0.15
.venv/bin/python -u ppo_direct.py --body-setup --angle-language --walk --walk-clock --walk-table --speed-line --walk-ramp 0.5:0.5 --step-motion --weight-first --own-shift --shift-roll --wait-free --fall-pen-step 10 \
  --stand-keep 2 --stand-from runs/ppo_walk_v1_best --std-reset 0.2 --walk-stand-p 0.3 \
  --land-wide 0.75 --catch 1.0 --formula 0.5 --walk-back 0.4 --alone 0.4 --hold-speed --push-prob 0.008 --push-speed 0.5 --quiet-frac 0.4 \
  --harness $HARN --harness-step 0.15 --harness-gentle \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v10 \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.2 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|no support|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
[[ $NAME == smoke* ]] && exit 0
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
echo "\n===== TESTS (~4 min): shoves while walking, forward, backward; 7 robots ====="
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 3 .venv/bin/python -u scripts/diag/walk_shove.py runs/$NAME 2>&1 | grep "m/s:" | tee logs/${NAME}_shove.txt
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 3 zsh -c '.venv/bin/python -u scripts/diag/verify_walk.py runs/'$NAME' $1 5' x 2>&1 | tee logs/${NAME}_walk.txt
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 3 zsh -c '.venv/bin/python -u scripts/diag/verify_walk.py runs/'$NAME' $1 5 -0.025,-0.05' x 2>&1 | tee logs/${NAME}_back.txt
echo "===== ALL DONE ====="
