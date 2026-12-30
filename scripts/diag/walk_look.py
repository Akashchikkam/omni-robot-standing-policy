"""§5.116 How the walk looks, in numbers: forward 0.1, no support, 2 starts x 8 s (only while up, first 2 s of walking left out).
    .venv/bin/python -u scripts/diag/walk_look.py h2 runs/ppo_walk_v13 runs/ppo_walk_v14"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

r = sys.argv[1]
for run in sys.argv[2:]:
    act, _, cfg = load_policy(run)
    e = make(r, cfg, 0.0); e.init_noise = 0.02; M, lift, up = [], [], 0
    for s in range(2):
        e.set_command([0, 0, 0], stepping=False)
        o, e.max_steps = e.reset(seed=1000 + s)[0], 10 ** 6
        L, a1, a2 = e.pelvis_z0, None, None
        for t in range(500):
            if t == 100: e.set_command([0.1, 0, 0], stepping=True)
            a = np.array(act(o), np.float32); o, _, term, _, _ = e.step(a); d = e.data
            if term: break
            if t >= 200:
                R = d.xmat[1].reshape(3, 3); f = [d.xmat[b].reshape(3, 3) for b in e.foot_bodies]
                jerk = np.abs(a - 2 * a1 + a2).mean() * 0.25
                M.append([np.degrees(np.arcsin(R[0, 2] * R[0, 0] + R[1, 2] * R[1, 0])), np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1))),
                          100 * abs(e._foot_width()) / L, 100 * e._stand_w / L, 100 * (L - d.xpos[1][2]) / L, np.degrees(jerk),
                          np.degrees(np.mean(np.abs(d.qvel[3:5])))])
                lift.append([100 * d.xpos[b][2] / L for b in e.foot_bodies])
            a2, a1 = a1 if a1 is not None else a, a
        up += not term
    if not M: print(f"{r:7s} {run.split('/')[-1]}: fell too early"); continue
    M, lift = np.array(M), np.array(lift)
    print(f"{r:7s} {run.split('/')[-1][-3:]} up {up}/2 | lean fwd {M[:,0].mean():+5.1f} deg | sway side {M[:,1].std():4.1f} deg | body wobble {M[:,6].mean():5.1f} deg/s | feet apart {M[:,2].mean():4.1f} (stand {M[:,3].mean():4.1f}) % leg | "
          f"body sinks {M[:,4].mean():+4.1f} % | foot lift L {np.ptp(np.percentile(lift[:,0],[2,98])):4.1f} R {np.ptp(np.percentile(lift[:,1],[2,98])):4.1f} % leg | shaky commands {M[:,5].mean():4.2f} deg", flush=True)
