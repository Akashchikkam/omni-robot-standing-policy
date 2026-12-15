#!/bin/zsh
# NEW METHOD, mixed bodies, round 3 (§5.65): BODY RECOGNITION. Continues ppo_mix_v1 (no stiffness-scaled range), 6M steps,
# same bodies/pool_mix (605 real-robot copies + 840 generated: 400 spread over ranges covering all 11 robots +25 %,
# 40 near each robot). New: a small head on the policy's history encoder must predict, from the last 0.5 s of
# sensing, the body's mass, height and hip/knee/ankle stiffness and strength (incl. ankle roll) - on EVERY body, as
# physical numbers, not robot names, so it learns to read bodies in general. Weight 0.1. Then probe + 11-robot check.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_mix_v3 ] && { echo "runs/ppo_mix_v3 exists, not overwriting"; exit 1; }
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
echo "===== TRAINING 6M on real-robot copies + generated bodies, continuing ppo_mix_v1, with body-recognition training (about 55 min) ====="
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --resume runs/ppo_mix_v1_backup \
  --init runs/one_student_v3_backup --name ppo_mix_v3 \
  --pool bodies/pool_mix --bases $B --envs 8 --steps 6000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_mix_v3.log
grep -q "^done" logs/ppo_mix_v3.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_mix_v3 runs/ppo_mix_v3_backup && chmod -R a-w runs/ppo_mix_v3_backup
echo "\n===== TRAINING DONE: runs/ppo_mix_v3 (backup made). Checking all 11 robots ====="
.venv/bin/python -u check_robots.py runs/ppo_mix_v3_backup 2>&1 | grep -v Warn | tee logs/check_mix_v3.log
.venv/bin/python -u scripts/diag/body_probe.py runs/ppo_mix_v3_backup 2>&1 | grep -v Warn | tee logs/probe_mix_v3.log
