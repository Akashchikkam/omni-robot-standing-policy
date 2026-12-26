#!/bin/zsh
# WALKING v6 (§5.103), 10M (~3 h), from runs/ppo_walk_v5: all 8 training robots + generated bodies, so the slower ones learn too. New vs v5:
# the support also comes back when a robot stops stepping (< 50 % of its steps) or going (< 25 % of the asked speed), not only when it falls.
# Harness: about where v5 ended, h1 back at 0.2 (it still walked there). Speeds up to 0.10. A checkpoint every 1M; Ctrl-C keeps them.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
NAME=${1:-ppo_walk_v6}; STEPS=${2:-10000000}
[ -e runs/$NAME/config.json ] && { echo "runs/$NAME exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== TRAINING $STEPS steps (10M = ~3 h). First ~1 min: loading bodies, no output ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:99:5,g1fast:99:5,h1:99:5,n1:99:5,apollo:99:5,h1_2:99:5,h2:99:5,adam_lite:99:5,proc:99:5
HARN=asimov:0.05,n1:0.0,h1_2:0.0,g1fast:0.1,h1:0.2,apollo:0.4,h2:0.05,adam_lite:0.3,proc:0.25
.venv/bin/python -u ppo_direct.py --body-setup --angle-language --walk --walk-clock --walk-table --speed-line --walk-ramp 0.5:0.5 --step-motion --weight-first --own-shift --shift-roll --wait-free --fall-pen-step 10 \
  --stand-keep 2 --stand-from runs/ppo_walk_v1_best --std-reset 0.2 --walk-stand-p 0.3 \
  --land-wide 0.75 --harness $HARN --harness-step 0.15 --harness-gentle \
  --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_walk_v5 \
  --init runs/one_student_v3_backup --name $NAME --exact-share 0.3 --share-floor 0.08 --ckpt-every 1000000 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps $STEPS --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.2 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 100 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/$NAME.log | grep --line-buffered -E "grown|critic:|harness|per robot|^\[upd .*0 \||done|Error|Trace"
grep -q "^done" logs/$NAME.log || { echo "training did not finish"; exit 1; }
cp -R runs/$NAME runs/${NAME}_backup && chmod -R a-w runs/${NAME}_backup
echo "\n===== TESTS (~4 min), no support: all 14 robots stand 10 s and walk 6 s at 0.1; then speeds 0 / 0.05 / 0.1 ====="
WHY=body_setup_check scripts/why_fall.sh runs/$NAME asimov,h1,h2,berkeley n1,r1,h1_2,talos t1,op3,apollo toddlerbot,g1fast,adam_lite
WHY=walk_exam scripts/why_fall.sh runs/$NAME asimov,n1,g1fast h1,h1_2,h2 apollo,adam_lite r1,t1,op3
cat logs/body_setup_check.log logs/walk_exam.log > logs/${NAME}_final.log
echo "===== ALL DONE ====="
