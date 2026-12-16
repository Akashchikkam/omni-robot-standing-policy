#!/bin/zsh
# Train on the real H1-2, H2 and Adam Lite too (§5.72, the user's decision: they are no longer unseen test robots).
# 2M steps from ppo_grid_v4 (symmetric). Their actual models (bodies/pool_real3, exact measurements; each episode adds
# the usual hidden +-15 % mass / motor / friction variation) join pool_proof_top (grid + top-heavy + real-robot
# copies). Same settings as grid_v4: left-right symmetry and body recognition on. Then 11-robot + lean checks.
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
[ -e runs/ppo_grid_v5 ] && { echo "runs/ppo_grid_v5 exists, not overwriting"; exit 1; }
export OMNI_TRAIN_ON=h1_2,h2,adam_lite
echo "===== 1/2 POOL: grid + top-heavy + real-robot copies + real H1-2, H2, Adam Lite ====="
.venv/bin/python - <<'PY'
import os
from pathlib import Path
d = Path("bodies/pool_proof_real"); d.mkdir(exist_ok=True)
for src in ("bodies/pool_proof_top", "bodies/pool_real3"):
    for f in Path(src).iterdir():
        if f.suffix in (".json", ".mjb") and not (d / f.name).exists():
            os.symlink(f.resolve(), d / f.name)
print("pool_proof_real:", sum(1 for f in d.iterdir() if f.suffix == ".json"), "bodies")
PY
echo "===== 2/2 TRAINING 2M steps from ppo_grid_v4 (~25 min) ====="
ST=$(cat ideal_stance_8.json)
B=asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,h1_2:8:5,h2:8:5,adam_lite:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --body-est 0.1 --mirror-w 1.0 --resume runs/ppo_grid_v4_backup \
  --init runs/one_student_v3_backup --name ppo_grid_v5 \
  --pool bodies/pool_proof_real --bases $B --envs 8 --steps 2000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.4 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_grid_v5.log
grep -q "^done" logs/ppo_grid_v5.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_grid_v5 runs/ppo_grid_v5_backup && chmod -R a-w runs/ppo_grid_v5_backup
echo "\n===== DONE: runs/ppo_grid_v5 (backup made). Checking the 11 robots + their lean ====="
.venv/bin/python -u check_robots.py runs/ppo_grid_v5_backup 2>&1 | grep -v Warn | tee logs/check_grid_v5.log
.venv/bin/python -u scripts/diag/lean_check.py runs/ppo_grid_v5_backup 2>&1 | grep -v Warn | tee logs/lean_grid_v5.log
