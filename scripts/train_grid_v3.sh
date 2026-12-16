#!/bin/zsh
# Even weight (§5.70), 2M steps from ppo_grid_v2 (9/11 robots stand). New, one rule for every robot: while standing
# quietly, a bonus (up to 1.5/step) for the same weight on both feet and the centre of mass in the middle between them
# (--even-w 1.5). Fixes the right-side lean (H1-2 70 % on the right foot, CoM 6.9 cm right). Same pool and settings
# as grid_v2 (body recognition stays on). Then the 11-robot check and the lean check.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_grid_v3 ] && { echo "runs/ppo_grid_v3 exists, not overwriting"; exit 1; }
echo "===== 1/3 BUILDING TOP-HEAVY BODIES (~2 min) ====="
.venv/bin/python -u proc_bodies_grid.py --pool pool_grid_top --upper 1.3,1.6 --every 4,3,1 --payloads 0 2>&1 \
  | grep --line-buffered -v Warn | tee logs/proc_bodies_grid_top.log | grep --line-buffered -E "done|SKIPPED"
echo "===== 2/3 POOL: grid + top-heavy + real-robot copies ====="
.venv/bin/python - <<'PY'
import os
from pathlib import Path
d = Path("bodies/pool_proof_top"); d.mkdir(exist_ok=True)
for src in ("bodies/pool_f4", "bodies/pool_grid", "bodies/pool_grid_top"):
    for f in Path(src).iterdir():
        if f.suffix in (".json", ".mjb") and not (d / f.name).exists():
            os.symlink(f.resolve(), d / f.name)
print("pool_proof_top:", sum(1 for f in d.iterdir() if f.suffix == ".json"), "bodies")
PY
echo "===== 3/3 TRAINING 2M steps from ppo_grid_v2, even weight on both feet (~20 min) ====="
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --even-w 1.5 --resume runs/ppo_grid_v2_backup \
  --init runs/one_student_v3_backup --name ppo_grid_v3 \
  --pool bodies/pool_proof_top --bases $B --envs 8 --steps 2000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_grid_v3.log
grep -q "^done" logs/ppo_grid_v3.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_grid_v3 runs/ppo_grid_v3_backup && chmod -R a-w runs/ppo_grid_v3_backup
echo "\n===== DONE: runs/ppo_grid_v3 (backup made). Checking the 11 robots + their lean ====="
.venv/bin/python -u check_robots.py runs/ppo_grid_v3_backup 2>&1 | grep -v Warn | tee logs/check_grid_v3.log
.venv/bin/python -u scripts/diag/lean_check.py runs/ppo_grid_v3_backup 2>&1 | grep -v Warn | tee logs/lean_grid_v3.log
