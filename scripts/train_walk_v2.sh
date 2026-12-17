#!/bin/zsh
# WALKING v2 (§5.78), 1M steps (first look) from runs/ppo_walk_v1_best (which stood but never walked). Same for every robot:
#  - a stepping rhythm: a stride clock (2 more inputs; one stride = 3 body time units, ~1 s on a 1 m robot), and a
#    reward (+1 per foot) for each foot doing what the rhythm says - left up for 40 % of the stride, then right
#  - a wider speed reward, so a slow first shuffle already pays
#  - bolder exploration (noise reset to 0.3) and a smaller fall cost (100) while it learns
#  - 20 % stand commands; command range 30 % -> 100 % over 1.5M; flat feet, no slip as in v1
# Checkpoints every 0.5M scored on standing + walking (11 robots x 4 commands) -> runs/ppo_walk_v2_best.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
mkdir -p runs/ppo_walk_v2 && cp runs/ppo_walk_v1_best/check.txt runs/ppo_walk_v2/start_check.txt
[ -e runs/ppo_walk_v2/config.json ] && { echo "runs/ppo_walk_v2 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_walk_v2 runs/ppo_walk_v1_best 5 --walk 2>&1 | grep --line-buffered -v Warn > logs/eval_walk_v2.log &
EVAL=$!
echo "===== TRAINING 1M steps (~12 min). Checkpoint tests: logs/eval_walk_v2.log ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-clock --std-reset 0.3 --walk-ramp 0.3:1.0 --walk-ramp-steps 750000 --walk-stand-p 0.2 \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v1_best \
  --init runs/one_student_v3_backup --name ppo_walk_v2 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 1000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_walk_v2.log | grep --line-buffered -E "grown|critic:|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_walk_v2.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_walk_v2 runs/ppo_walk_v2_backup && chmod -R a-w runs/ppo_walk_v2_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_walk_v2.log
echo "\n===== WALKING TEST of the final policy ====="
OMNI_TRAIN_ON=h1_2,h2,adam_lite .venv/bin/python -u scripts/diag/walk_check.py runs/ppo_walk_v2_backup 2>&1 | grep --line-buffered -v Warn | tee logs/walk_v2_final.log
