#!/bin/zsh
# Fair training (§5.73), 5M steps from ppo_grid_v5 (105/121 standing starts; H1 lost). Same bodies and rules as grid_v5
# (symmetry + body recognition), plus three fixes to how training is run, the same for every robot:
#  - 30 % of each real robot's episodes on its EXACT real model, not a variant (--exact-share 0.3)
#  - no robot starved: every real robot gets at least 8 % of the steps however well it does (--share-floor 0.08)
#  - a checkpoint every 0.5M steps, each tested on the 11 real robots WHILE training (5 starts each);
#    the best one (most standing, no robot lost) is kept as runs/ppo_grid_v6_best
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_grid_v6 ] && { echo "runs/ppo_grid_v6 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
.venv/bin/python -u scripts/diag/eval_ckpts.py ppo_grid_v6 runs/ppo_grid_v5_backup 5 > logs/eval_grid_v6.log 2>&1 &
EVAL=$!
echo "===== TRAINING 5M steps from ppo_grid_v5 (~1 h 15 min; checkpoints tested as it goes: logs/eval_grid_v6.log) ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_grid_v5_backup \
  --init runs/one_student_v3_backup --name ppo_grid_v6 --exact-share 0.3 --share-floor 0.08 --ckpt-every 500000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 5000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.3 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_grid_v6.log | grep --line-buffered -E "^\[upd .*0 \||curriculum|done|Error|Trace"
grep -q "^done" logs/ppo_grid_v6.log || { echo "training did not finish"; kill $EVAL; exit 1; }
cp -R runs/ppo_grid_v6 runs/ppo_grid_v6_backup && chmod -R a-w runs/ppo_grid_v6_backup
echo "\n===== TRAINING DONE. Finishing the checkpoint tests ====="
wait $EVAL
cat logs/eval_grid_v6.log
