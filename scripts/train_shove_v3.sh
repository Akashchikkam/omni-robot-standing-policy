#!/bin/zsh
# RECOVERY STEPS v2 (§5.76), 2M steps from runs/ppo_shove_v2_best - a test of the fixes from the shove trace (the policy
# never stepped toward a fall; it lifted the unloaded foot and hung on one leg until that foot rolled). Same for every
# robot: a one-off bonus when a foot LANDS after a shove, by how close it lands to the capture point; a cost for more
# than 0.4 s on one leg after a shove; cost for a grounded foot tilted > 5 deg; small shoves first (ladder 0.4 -> 0.8
# over 1.5M); exploration x1.5 right after a shove. Checkpoints scored on standing + shoves -> runs/ppo_shove_v3_best.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
mkdir -p runs/ppo_shove_v3 && cp runs/ppo_shove_v2_best/check.txt runs/ppo_shove_v3/start_check.txt
[ -e runs/ppo_shove_v3/config.json ] && { echo "runs/ppo_shove_v3 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_shove_v3 runs/ppo_shove_v2_best 5 --shoves 2>&1 | grep --line-buffered -v Warn > logs/eval_shove_v3.log &
EVAL=$!
echo "===== TRAINING 2M steps (~40 min). Checkpoint tests: logs/eval_shove_v3.log ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:3:3,g1fast:3:3,h1:3:3,n1:3:3,apollo:3:3,h1_2:3:3,h2:3:3,adam_lite:3:3,proc:3:3
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_shove_v2_best \
  --init runs/one_student_v3_backup --name ppo_shove_v3 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --push-prob 0.008 --push-speed-ramp 0.4:0.8 --push-ramp-steps 1500000 --step-recovery-v2 --shove-explore 1.5 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 2000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_shove_v3.log | grep --line-buffered -E "^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_shove_v3.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_shove_v3 runs/ppo_shove_v3_backup && chmod -R a-w runs/ppo_shove_v3_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_shove_v3.log
