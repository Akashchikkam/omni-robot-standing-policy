#!/bin/zsh
# NEW METHOD, mixed bodies, round 4 (§5.66): LOG-SCALE RANGES. Continues ppo_mix_v1 (best stander), 6M steps, no body-est.
# Same as mix_v1 except the 840 generated bodies (bodies/pool_all_log) spread each range in multiples (log scale: as
# many bodies between 0.1 and 1 as between 1 and 10), so the soft/weak/light end is covered as densely as the rest:
# ankle stiffness < 0.06: 22 -> 99 bodies, ankle-roll force < 0.03: 9 -> 89 (of 400). Then 11-robot check + probe.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_mix_v4 ] && { echo "runs/ppo_mix_v4 exists, not overwriting"; exit 1; }
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
echo "===== TRAINING 6M on real-robot copies + generated bodies, continuing ppo_mix_v1, on log-scale generated bodies (about 55 min) ====="
.venv/bin/python -u ppo_direct.py --angle-language --resume runs/ppo_mix_v1_backup \
  --init runs/one_student_v3_backup --name ppo_mix_v4 \
  --pool bodies/pool_mix_log --bases $B --envs 8 --steps 6000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_mix_v4.log
grep -q "^done" logs/ppo_mix_v4.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_mix_v4 runs/ppo_mix_v4_backup && chmod -R a-w runs/ppo_mix_v4_backup
echo "\n===== TRAINING DONE: runs/ppo_mix_v4 (backup made). Checking all 11 robots ====="
.venv/bin/python -u check_robots.py runs/ppo_mix_v4_backup 2>&1 | grep -v Warn | tee logs/check_mix_v4.log
.venv/bin/python -u scripts/diag/body_probe.py runs/ppo_mix_v4_backup 2>&1 | grep -v Warn | tee logs/probe_mix_v4.log
