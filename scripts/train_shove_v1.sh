#!/bin/zsh
# PHASE 1 - SHOVES (§5.74). 5M steps from runs/ppo_grid_v6_best (52/55 standing). Same bodies and rules as grid_v6
# (symmetry, body recognition, exact real models 30 %, every real robot >= 8 % of steps). New, the same for every robot:
#  - shove ladder: the top shove speed rises from 0.6 to 1.2 m/s over the first 4M steps (x sqrt(height / 0.75 m), so a
#    small robot is not hit as hard as a big one); shoves twice as often (push prob 0.008)
#  - shoves start 3 s into an episode, at least 3 s apart (was 8 s / 5 s)
#  - every 0.5M steps a checkpoint is tested on the 11 real robots: standing (5 starts) + 16 shoves each; the best by
#    standing + shoves, with no standing robot lost, is kept as runs/ppo_shove_v1_best
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_shove_v1/config.json ] && { echo "runs/ppo_shove_v1 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_shove_v1 runs/ppo_grid_v6_best 5 --shoves 2>&1 | grep --line-buffered -v Warn > logs/eval_shove_v1.log &
EVAL=$!
echo "===== TRAINING 5M steps (~1 h 30 min). Checkpoint tests: logs/eval_shove_v1.log ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:3:3,g1fast:3:3,h1:3:3,n1:3:3,apollo:3:3,h1_2:3:3,h2:3:3,adam_lite:3:3,proc:3:3
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_grid_v6_best_resume \
  --init runs/one_student_v3_backup --name ppo_shove_v1 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --push-prob 0.008 --push-speed-ramp 0.6:1.2 --push-ramp-steps 4000000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 5000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_shove_v1.log | grep --line-buffered -E "^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_shove_v1.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_shove_v1 runs/ppo_shove_v1_backup && chmod -R a-w runs/ppo_shove_v1_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_shove_v1.log
