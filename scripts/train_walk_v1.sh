#!/bin/zsh
# PHASE 2 - WALKING (§5.77), 5M steps from runs/ppo_shove_v1_best (52/55 standing). The policy gets 3 new inputs - a
# command: forward speed, sideways speed, turn rate, in body units (the same effort for every robot size); they start
# at zero weight, so on day one it is exactly the standing policy. 30 % of commands are 'stand' (the standing reward as
# before); the rest pay for following the command, steps in the air 0.2-0.5 s, flat feet on the ground (no rolled
# feet), no foot sliding. Command range grows 20 % -> 100 % of (forward 0.2, sideways 0.08, turn 0.4) over 4M; a new
# command every 5 s. Normal shoves stay on. Same process: exact real models, no robot starved, symmetry, checkpoints
# every 0.5M scored on standing + walking (11 robots x 4 commands), best -> runs/ppo_walk_v1_best.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
mkdir -p runs/ppo_walk_v1 && cp runs/ppo_shove_v1_best/check.txt runs/ppo_walk_v1/start_check.txt
[ -e runs/ppo_walk_v1/config.json ] && { echo "runs/ppo_walk_v1 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_walk_v1 runs/ppo_shove_v1_best 5 --walk 2>&1 | grep --line-buffered -v Warn > logs/eval_walk_v1.log &
EVAL=$!
echo "===== TRAINING 5M steps (~1 h 30 min). Checkpoint tests: logs/eval_walk_v1.log ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --walk --walk-ramp 0.2:1.0 --walk-ramp-steps 4000000 --walk-stand-p 0.3 \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_shove_v1_best \
  --init runs/one_student_v3_backup --name ppo_walk_v1 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 5000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_walk_v1.log | grep --line-buffered -E "grown|critic:|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/ppo_walk_v1.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_walk_v1 runs/ppo_walk_v1_backup && chmod -R a-w runs/ppo_walk_v1_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_walk_v1.log
