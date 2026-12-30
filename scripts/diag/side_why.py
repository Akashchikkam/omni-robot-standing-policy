"""§5.117 Why no sideways steps: share of the asked sideways speed (left 0.04, 2 starts, 8 s) with parts of the step formula changed.
    .venv/bin/python -u scripts/diag/side_why.py runs/ppo_walk_v15 h2"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1]); r, out = sys.argv[2], []
for name, land, gain, formula in (("now", 0, 1, .5), ("land fixed", 1, 1, .5), ("fixed, step x2", 1, 2, .5), ("fixed, step x3", 1, 3, .5), ("fixed, full formula", 1, 1, 1.)):
    e = make(r, cfg, 0.0); e.init_noise = 0.02; e.set_formula(formula); e.side_land, e.side_gain = bool(land), gain; S, up = [], 0
    for s in range(2):
        e.set_command([0, 0, 0], stepping=False); o, e.max_steps, way = e.reset(seed=1000 + s)[0], 10 ** 6, 0.0
        for t in range(400):
            if t == 100: e.set_command([0, .04, 0], stepping=True)
            o, _, term, _, _ = e.step(np.array(act(o), np.float32))
            if t >= 100: way += e._body_velocity()[1] / 300
            if term: break
        S.append(way / .04); up += not term
    out.append(f"{name} {np.mean(S):4.0%} up {up}/2")
print(f"{r:7s} | " + " | ".join(out), flush=True)
