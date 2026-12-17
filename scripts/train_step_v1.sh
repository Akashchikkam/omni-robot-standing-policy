#!/bin/zsh
# STEPPING IN PLACE v1 (§5.79), 1M steps, walking stage 1, from runs/ppo_walk_v1_best (stands 53/55, never stepped).
# Same rules for every robot. Commands are only "stand still" (30 %) or "step in place" (70 %), switching every 5 s.
# Step-in-place reward pays ONLY for: weight moved onto the standing foot, and the rhythm's foot lifted (up to 4 % of
# leg length). Standing still under "step" earns ~0. Costs: both feet up, tilted landing, drifting, sliding feet.
# No checkpoint tests during training (they halved the speed); full tests at the end.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_step_v1/config.json ] && { echo "runs/ppo_step_v1 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING 1M steps (~15 min; speed falls from ~2,000/s to ~1,100/s after 2 min as the Mac heats up) ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-clock --step-only --std-reset 0.3 --walk-stand-p 0.3 \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v1_best \
  --init runs/one_student_v3_backup --name ppo_step_v1 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 1000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_step_v1.log | grep --line-buffered -E "grown|critic:|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_step_v1.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_step_v1 runs/ppo_step_v1_backup && chmod -R a-w runs/ppo_step_v1_backup
echo "\n===== STEPPING TEST (policy alone, no noise; 8 robots) ====="
.venv/bin/python -u scripts/diag/walk_reward_breakdown.py runs/ppo_step_v1_backup asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite 0 --policy-only 2>&1 \
  | grep --line-buffered -v -i "warn\|std = " | tee logs/step_v1_final.log
echo "\n===== STANDING TEST (3 starts x 11 robots) ====="
.venv/bin/python -u check_robots.py runs/ppo_step_v1_backup --starts=3 2>&1 | grep --line-buffered -v Warn | tee -a logs/step_v1_final.log
