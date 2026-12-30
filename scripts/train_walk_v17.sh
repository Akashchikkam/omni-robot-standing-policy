#!/bin/zsh
# WALKING v17 (§5.118), RL FOLLOWS THE COMMAND, 2M (~45 min), from runs/ppo_walk_v16 (there the formula alone set speed and turn, and much of
# the way was slid, not stepped). New vs v16:
#  - pay for each step, tick by tick while the foot is in the air: 0 where it left, 1 at the place the asked speed needs (20 per step)
#  - half of the exploration noise lasts ~0.3 s instead of one tick, so a bigger step is really tried
#  - "step toward the fall" no longer counts walking slower than asked as a fall (it set the feet back)
#  - practice: forward 30 %, back 20 %, sideways 25 %, turn 15 %, forward + turn 10 %
# Same rule for every robot.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_walk_v17}; STEPS=${2:-2000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING $STEPS steps (2M = ~40 min). First ~1 min: loading bodies, no output ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:3:4,g1fast:3:4,h1:3:4,n1:3:4,apollo:3:4,h1_2:3:4,h2:3:4,adam_lite:3:4,proc:3:4
HARN=asimov:0.05,n1:0.0,h1_2:0.0,g1fast:0.05,h1:0.7,apollo:0.7,h2:0.0,adam_lite:0.1,proc:0.1
.venv/bin/python -u ppo_direct.py --body-setup --angle-language --walk --walk-clock --walk-table --speed-line --walk-ramp 0.5:0.5 --step-motion --weight-first --own-shift --shift-roll --wait-free --fall-pen-step 10 \
  --stand-keep 2 --stand-from runs/ppo_walk_v1_best --std-reset 0.2 --walk-stand-p 0.3 \
  --land-wide 0.75 --catch 1.0 --formula 0.5 --walk-back 0.4 --alone 0.4 --hold-speed --both-sides --walk-dirs --feet-w 1.5 --smooth-w 1 --side-steps 2 --dir-mix 30 20 25 15 10 --step-w 20 --noise-hold 0.93 --avg-policy 0.99 --push-prob 0.008 --push-speed 0.5 --quiet-frac 0.4 \
  --harness $HARN --harness-step 0.15 --harness-gentle \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v16 \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.2 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|no support|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
[[ $NAME == smoke* ]] && exit 0
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
echo "\n===== TESTS (~5 min): shoves while walking, all directions, straight, style; 7 robots ====="
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 3 .venv/bin/python -u scripts/diag/walk_shove.py runs/$NAME 2>&1 | grep --line-buffered "m/s:" | tee logs/${NAME}_shove.txt
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 4 zsh -c '.venv/bin/python -u scripts/diag/directions.py runs/'$NAME' $1 5' x 2>&1 | tee logs/${NAME}_dirs.txt
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 3 .venv/bin/python -u scripts/diag/straight.py runs/$NAME 2>&1 | tee logs/${NAME}_straight.txt
echo h2 h1_2 g1fast asimov n1 r1 t1 | xargs -n 1 -P 4 zsh -c '.venv/bin/python -u scripts/diag/walk_look.py $1 runs/'$NAME x 2>&1 | grep -v Warn | tee logs/${NAME}_look.txt
echo "===== ALL DONE ====="
