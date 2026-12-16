#!/bin/zsh
# PHASE 1b - RECOVERY STEPS (§5.75). 5M steps from runs/ppo_shove_v1_best. Same as shove_v1, plus, the same for every
# robot: after a shove a 2 s free window (no feet-in-place / still / flat / even-weight rules) then 1 s ramp back;
# a capture-point reward (put a foot where the falling body needs it); a cost for any foot on the ground tilted more
# than 5 deg (no landing on the edge of the foot); exploration x1.5 for 1.5 s after a shove. Shove ladder 0.5 -> 1.0.
# Checkpoints scored on standing + shoves; best (no standing robot lost) -> runs/ppo_shove_v2_best.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
mkdir -p runs/ppo_shove_v2 && cp runs/ppo_shove_v1_best/check.txt runs/ppo_shove_v2/start_check.txt
[ -e runs/ppo_shove_v2/config.json ] && { echo "runs/ppo_shove_v2 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_shove_v2 runs/ppo_shove_v1_best 5 --shoves 2>&1 | grep --line-buffered -v Warn > logs/eval_shove_v2.log &
EVAL=$!
echo "===== TRAINING 5M steps (~1 h 30 min). Checkpoint tests: logs/eval_shove_v2.log ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:3:3,g1fast:3:3,h1:3:3,n1:3:3,apollo:3:3,h1_2:3:3,h2:3:3,adam_lite:3:3,proc:3:3
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_shove_v1_best \
  --init runs/one_student_v3_backup --name ppo_shove_v2 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --push-prob 0.008 --push-speed-ramp 0.5:1.0 --push-ramp-steps 4000000 --step-recovery --shove-explore 1.5 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 5000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_shove_v2.log | grep --line-buffered -E "^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_shove_v2.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_shove_v2 runs/ppo_shove_v2_backup && chmod -R a-w runs/ppo_shove_v2_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_shove_v2.log
