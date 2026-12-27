"""How much does walking depend on the built-in step formula? The policy stays on, the formula's joint moves are scaled down (1 = as trained, 0 = none).
Stand 2 s, walk 8 s at 0.1, no support. Also: size of the policy's own joint moves next to the formula's (rad, rms over the hip, knee and ankle joints).
    .venv/bin/python -u scripts/diag/formula_share.py runs/ppo_walk_v7 h2,n1 [starts]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from stand_env import ACTION_SCALE
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for r in sys.argv[2].split(","):
    e = make(r, cfg, 0.0)
    e.init_noise, table, out = 0.02, e.step_table, []
    for k in (1.0, 0.75, 0.5, 0.25, 0.0):
        e.step_table = lambda k=k: k * table()
        up = made = asked = 0
        secs, fwd, P, F = [], [], [], []
        for s in range(N):
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps = e.reset(seed=3000 + s)[0], 10 ** 6
            for t in range(500):
                if t == 100:
                    e.set_command([0.1, 0, 0], stepping=True); x0 = e.data.qpos[0]
                a = np.array(act(o), np.float32)
                if t > 150:
                    P.append(ACTION_SCALE * a * (e.valid > 0)); F.append(e.step_table())
                o, _, term, _, _ = e.step(a)
                if term:
                    break
            up += not term; made += e._steps_made; asked += e._steps_asked; secs.append((t + 1) / 50 - 2); fwd.append(e.data.qpos[0] - x0 if t > 100 else 0.0)
        rms = lambda X: np.sqrt(np.mean((np.array(X) - np.mean(X, 0)) ** 2)) if X else 0.0
        out.append(f"x{k:g}: up {up}/{N} ({np.mean(secs):.1f} s) steps {made}/{asked} fwd {np.mean(fwd):.2f} m" + (f" [moves: policy {rms(P):.3f}, formula {rms(F):.3f}]" if k == 1 else ""))
    print(f"{r:7s} | " + " | ".join(out), flush=True)
