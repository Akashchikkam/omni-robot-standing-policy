#!/bin/zsh
# PROOF RUN (§5.68): every combination of body mass x height x payload over the range our 11 robots span.
#  1) build bodies/pool_grid: 312 masses (3.15-80.9 kg, 0.25) x 111 heights (51-183 cm, 1.2) x 5 payloads
#     (0-2 kg, a box held in front) = 173,160 human-proportioned bodies (~1 h; resumes if stopped)
#  2) bodies/pool_proof = pool_grid + the 605 real-robot copies (pool_f4)
#  3) continue ppo_mix_v1 (best brain) for 30M steps (~4.5 h), generated bodies up to 50 % of the data
#  4) check the 11 real robots
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = "new-method-angle-language" ] || { echo "switch to branch new-method-angle-language first"; exit 1; }
echo "===== 1/4 BUILDING 173,160 BODIES (about 1 hour) ====="
.venv/bin/python -u proc_bodies_grid.py --pool pool_grid 2>&1 | grep --line-buffered -v Warn | tee logs/proc_bodies_grid.log | grep --line-buffered -vE "SKIPPED"
n=$(ls bodies/pool_grid | grep -c '\.json$'); echo "bodies built: $n"
[ "$n" -gt 170000 ] || { echo "build incomplete - rerun this script to resume"; exit 1; }
echo "===== 2/4 POOL: grid + real-robot copies ====="
.venv/bin/python - <<'PY'
import os
from pathlib import Path
d = Path("bodies/pool_proof"); d.mkdir(exist_ok=True)
for src in ("bodies/pool_f4", "bodies/pool_grid"):
    for f in Path(src).iterdir():
        if f.suffix in (".json", ".mjb") and not (d / f.name).exists():
            os.symlink(f.resolve(), d / f.name)
print("pool_proof:", sum(1 for f in d.iterdir() if f.suffix == ".json"), "bodies")
PY
[ -e runs/ppo_grid_v1 ] && { echo "runs/ppo_grid_v1 exists, not overwriting"; exit 1; }
echo "===== 3/4 TRAINING 30M steps from ppo_mix_v1 (about 4.5 hours) ====="
ST=$(cat ideal_stance.json)
B=asimov,g1fast,h1,n1,apollo,proc
CALM=asimov:8:5,g1fast:8:5,h1:8:5,n1:8:5,apollo:8:5,proc:8:5
.venv/bin/python -u ppo_direct.py --angle-language --resume runs/ppo_mix_v1_backup \
  --init runs/one_student_v3_backup --name ppo_grid_v1 \
  --pool bodies/pool_proof --bases $B --envs 8 --steps 30000000 --gamma 0.995 \
  --lr-actor 3e-4 --std 0.4 --episode-s 20 --need-sampling --max-share 0.25 --focus proc --focus-share 0.5 \
  --push-calm $CALM --flat-feet 5 --flat-w 3.0 --up-w 0.2 --quiet-w 1.5 --foot-level 0.1 --foot-level-roll \
  --task recover9 --fall-pen 200 --ladder $B --spread-pen 1 --stance "$ST" --cache 16 \
  2>&1 | grep --line-buffered -v Warn | tee logs/ppo_grid_v1.log
grep -q "^done" logs/ppo_grid_v1.log || { echo "training did not finish"; exit 1; }
cp -R runs/ppo_grid_v1 runs/ppo_grid_v1_backup && chmod -R a-w runs/ppo_grid_v1_backup
echo "\n===== 4/4 CHECKING THE 11 REAL ROBOTS ====="
.venv/bin/python -u check_robots.py runs/ppo_grid_v1_backup 2>&1 | grep -v Warn | tee logs/check_grid_v1.log
