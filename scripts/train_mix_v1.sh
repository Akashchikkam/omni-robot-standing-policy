#!/bin/zsh
# NEW METHOD, mixed bodies (§5.62). Continues ppo_newmethod_v2 (best so far, 8/11 robots), 6M steps, on bodies/pool_mix:
#  - 605 copies of the 5 real training robots (pool_f4: real structure, details right)
#  - 840 generated bodies (pool_all, proc_bodies.py): ranges from ALL 11 measured robots (measure_all_robots.json),
#    widened 25 % on each side (floor 0.5 x min) so they cover and exceed every robot;
#    40 bodies near each of the 11 robots (each number x 1 +- 15 %) + 400 spread evenly over the full ranges.
#    By the user's choice (2026-12-14) H1-2, H2 and Adam Lite's measurements are used, so they are no longer unseen.
# Same method settings: angle language, ideal stand pose (ideal_stance.json for the 5 real robots, baked into the
# generated bodies), roll-only foot levelling, flat-feet pay, no shove in the first 8 s.
# Generated bodies may take up to 50 % of the data. Check afterwards: .venv/bin/python check_robots.py runs/ppo_mix_v1_backup
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_mix_v1 ] && { echo "runs/ppo_mix_v1 exists, not overwriting"; exit 1; }
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
echo "===== TRAINING 6M on real-robot copies + generated bodies, continuing ppo_newmethod_v2 (about 55 min) ====="
.venv/bin/python -u ppo_direct.py --angle-language --resume runs/ppo_newmethod_v2_backup \
  --init runs/one_student_v3_backup --name ppo_mix_v1 \
  --pool bodies/pool_mix --bases $B --envs 8 --steps 6000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_mix_v1.log
grep -q "^done" logs/ppo_mix_v1.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_mix_v1 runs/ppo_mix_v1_backup && chmod -R a-w runs/ppo_mix_v1_backup
echo "\n===== TRAINING DONE: runs/ppo_mix_v1 (backup made). Checking all 11 robots ====="
.venv/bin/python -u check_robots.py runs/ppo_mix_v1_backup 2>&1 | grep -v Warn | tee logs/check_mix_v1.log
