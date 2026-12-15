#!/bin/zsh
# NEW METHOD, mixed bodies, round 2 (§5.64). Continues ppo_mix_v1 (8/11 + Adam 2/3) on the same bodies/pool_mix, 6M steps,
# adding ONE rule for every robot: each joint's command range x clip(reference stiffness / its stiffness, 1, 4), stiffness
# in body units (kp / (M g L)). H2 ankle x2.7, H1-2 x2.5, Apollo x1.4, Adam x1.2, H1 ankle x2.0; stiff robots x1.
# Step 0 (~3 min): mix_v1 with the new rule but NOT retrained, on all 11 robots (shows what the rule alone does).
# Same bodies and settings as mix_v1 otherwise. Check afterwards: .venv/bin/python check_robots.py runs/ppo_mix_v2_backup
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_mix_v2 ] && { echo "runs/ppo_mix_v2 exists, not overwriting"; exit 1; }
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
echo "===== STEP 0: mix_v1 + new command range, not retrained (~3 min) ====="
.venv/bin/python -u check_robots.py runs/ppo_mix_v1_backup --cmd-scale 2>&1 | grep -v Warn
echo "===== TRAINING 6M on real-robot copies + generated bodies, continuing ppo_mix_v1, with the stiffness-scaled command range (about 55 min) ====="
.venv/bin/python -u ppo_direct.py --angle-language --cmd-scale --resume runs/ppo_mix_v1_backup \
  --init runs/one_student_v3_backup --name ppo_mix_v2 \
  --pool bodies/pool_mix --bases $B --envs 8 --steps 6000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_mix_v2.log
grep -q "^done" logs/ppo_mix_v2.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_mix_v2 runs/ppo_mix_v2_backup && chmod -R a-w runs/ppo_mix_v2_backup
echo "\n===== TRAINING DONE: runs/ppo_mix_v2 (backup made). Checking all 11 robots ====="
.venv/bin/python -u check_robots.py runs/ppo_mix_v2_backup 2>&1 | grep -v Warn | tee logs/check_mix_v2.log
