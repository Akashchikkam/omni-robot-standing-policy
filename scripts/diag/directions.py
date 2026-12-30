"""§5.115 Every direction, no support: 2 s standing, 8 s walking, new starts (seeds 1000+). Share of the asked speed reached, seen from the robot's own body.
"steps" = the part of the asked way the feet really stepped (carried through the air); less than the body's way = it slid.
Passed = no fall, more than 60 % of the steps, at least half of the asked way.   FORMULA=1 POLICY=0: other share of the formula, policy switched off   SEED=5000: other starts
    .venv/bin/python -u scripts/diag/directions.py runs/ppo_walk_v14 h2,n1 [starts]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

DIRS = {"forward": (0.1, 0, 0), "back": (-0.05, 0, 0), "left": (0, 0.04, 0), "right": (0, -0.04, 0), "turn left": (0, 0, 0.15), "turn right": (0, 0, -0.15)}
act, _, cfg = load_policy(sys.argv[1])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    if "FORMULA" in os.environ: e.set_formula(float(os.environ["FORMULA"]))
    for name, cmd in DIRS.items():
        cmd, ok, up, S, ST = np.array(cmd, float), 0, 0, [], []
        k = int(np.argmax(np.abs(cmd)))
        for s in range(N):
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps, way = e.reset(seed=int(os.environ.get("SEED", 1000)) + s)[0], 10 ** 6, np.zeros(3)
            at, trod = [None, None], np.zeros(3)
            for t in range(500):
                if t == 100: e.set_command(cmd, stepping=True)
                o, _, term, _, _ = e.step(np.array(act(o), np.float32) if os.environ.get("POLICY") != "0" else np.zeros(13, np.float32))
                if t >= 100:
                    way += e._body_velocity() / 400
                    d, L, sw = e.data, max(e.pelvis_z0, 0.05), e._swing()
                    for i, b in enumerate(e.foot_bodies):
                        if sw[i] and at[i] is None:
                            f = d.xmat[1].reshape(3, 3)[:2, 0]
                            at[i] = (d.xpos[b][:2].copy(), d.xmat[b].reshape(3, 3).copy(), f / np.hypot(*f))
                        elif at[i] is not None and not sw[i]:
                            p, R0, (fx, fy) = at[i]; g, R = d.xpos[b][:2] - p, d.xmat[b].reshape(3, 3) @ R0.T
                            trod += 0.5 * np.array([(fx * g[0] + fy * g[1]) / L, (-fy * g[0] + fx * g[1]) / L, np.arctan2(R[1, 0], R[0, 0])]); at[i] = None
                if term: break
            up += not term
            S.append(way[k] / cmd[k])
            ST.append(trod[k] / (400 * 0.02 * np.sqrt(9.81 / max(e.pelvis_z0, 0.05)) * cmd[k]))      # both feet together carry the body once per stride
            ok += not term and e._steps_made > 0.6 * e._steps_asked and S[-1] >= 0.5
        out.append(f"{name} {ok}/{N} up {up} {np.mean(S):4.0%} steps {np.mean(ST):4.0%}")
    print(f"{r:7s} | " + " | ".join(out), flush=True)
