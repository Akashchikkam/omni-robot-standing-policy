"""§5.114 How strongly does the policy itself react to the asked speed? Same robot, same moment, only the speed number in its input is changed.
    .venv/bin/python -u scripts/diag/speed_sense.py runs/ppo_walk_v13 g1fast"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from stand_env import ACTION_SCALE
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
n = np.load(sys.argv[1] + "/hist_norm.npz")
if sys.argv[2].startswith("h2"):
    print("input scale (mean, std): speed command", n["mean"][75], n["std"][75], "| clock", n["std"][78:80], "| joint angles", np.round(n["std"][10:16], 3))
for r in sys.argv[2].split(","):
    e = make(r, cfg, 0.0); e.init_noise = 0.02; e.set_command([0, 0, 0], stepping=False); o = e.reset(seed=1000)[0]; D, F = [], []
    J = e._flex_idx()["hip_pitch"]
    for t in range(500):
        if t == 100: e.set_command([0.05, 0, 0], stepping=True)
        if t > 200:
            a = []
            for v in (0.1, -0.05):
                q = np.array(o, np.float32); q.reshape(13, 80)[:, 75] = 4 * v; a.append(np.asarray(act(q)))
            D.append(ACTION_SCALE * (a[0] - a[1])[J] * (np.asarray(e._cmd_scale()) * np.ones(13) if e.cmd_scale_on else np.ones(13))[J]); F.append(e.stride() / 0.05 * 0.15 * e.formula)
        o, _, term, _, _ = e.step(np.array(act(o), np.float32))
        if term: break
    print(f"{r:7s} hip move that belongs to the change from -0.05 to 0.1: policy {np.degrees(np.sqrt(np.mean(np.square(D)))):.2f} deg, formula {np.degrees(np.sqrt(np.mean(np.square(F)))):.2f} deg", flush=True)
