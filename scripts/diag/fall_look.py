"""§5.115 Look at one robot walking forward at one speed, no support: when it falls, which way, and what the speed and the hip do before.
    .venv/bin/python -u scripts/diag/fall_look.py runs/ppo_walk_v14 h2 0.1 [formula]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

run, r, v = sys.argv[1], sys.argv[2], float(sys.argv[3])
act, _, cfg = load_policy(run)
e = make(r, cfg, 0.0); e.init_noise = 0.02
if len(sys.argv) > 4: e.set_formula(float(sys.argv[4]))
T, W = [], []
for s in range(3):
    e.set_command([0, 0, 0], stepping=False)
    o, e.max_steps = e.reset(seed=1000 + s)[0], 10 ** 6; V, P = [], []
    for t in range(500):
        if t == 100: e.set_command([v, 0, 0], stepping=True)
        o, _, term, _, _ = e.step(np.array(act(o), np.float32))
        R = e.data.xmat[1].reshape(3, 3); V.append(e._body_velocity()); P.append(np.degrees([np.arcsin(np.clip(R[0, 2], -1, 1)), np.arcsin(np.clip(-R[1, 2], -1, 1))]))
        if term: break
    V, P = np.array(V), np.array(P); T.append((len(V) - 100) * 0.02 if term else 99)
    if s == 0:
        k = np.arange(100, len(V), 25); W = [f"{(i-100)*.02:.1f}s v {V[i:i+25,0].mean()/v:.0%} side {V[i:i+25,1].mean():+.3f} turn {V[i:i+25,2].mean():+.2f} lean {P[i:i+25,0].mean():+.0f}/{P[i:i+25,1].mean():+.0f}" for i in k]
print(f"{run.split('/')[-1]} {r} at {v}: falls after {['%.1f s' % x if x < 99 else 'no fall' for x in T]}\n   " + " | ".join(W[:9]), flush=True)
