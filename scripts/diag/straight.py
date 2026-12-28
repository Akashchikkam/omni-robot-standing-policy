"""§5.113 Does a robot walk straight? 20 s per walk, no support, 2 starts: how far it turned, how far it slid sideways (seen from its own body), falls.
    .venv/bin/python -u scripts/diag/straight.py runs/ppo_walk_v11 h2,n1 [speeds 0.1,-0.05]
    BOTH=1 ...: the policy is asked twice, for the robot and for its mirror image, and the mean is used, so left and right are treated exactly alike"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
if os.environ.get("BOTH"):
    from mirror import mirror_act_np, mirror_obs_np
    one, FR = act, cfg.get("frame", 80)
    act = lambda o: 0.5 * (np.asarray(one(o)) + mirror_act_np(np.asarray(one(mirror_obs_np(np.asarray(o), True, FR).astype(np.float32)))))
for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    e.set_straight(1.0)                                # only to show what this pay would be
    for V in [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else (0.1, -0.05):
        T, S, X, up, pay = [], [], [], 0, []
        for s in range(2):
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps = e.reset(seed=1000 + s)[0], 10 ** 6
            turn = side = fwd = 0.0
            for t in range(1100):
                if t == 100:
                    e.set_command([V, 0, 0], stepping=True); y0, p0 = e._yaw(), e.data.qpos[:2].copy()
                o, _, term, _, _ = e.step(np.array(act(o), np.float32))
                if t >= 100:
                    y, p = e._yaw(), e.data.qpos[:2].copy()
                    turn += (y - y0 + np.pi) % (2 * np.pi) - np.pi
                    side += float(np.dot(p - p0, [-np.sin(y), np.cos(y)]))
                    fwd += float(np.dot(p - p0, [np.cos(y), np.sin(y)]))
                    y0, p0 = y, p
                    if "straight" in e._walk_terms: pay.append(e._walk_terms["straight"])
                if term:
                    break
            secs = max((t - 99) / 50, 1e-9)
            up += not term
            T.append(np.degrees(turn) / secs * 10); S.append(side / secs * 10); X.append(fwd / secs / (V * np.sqrt(9.81 * e.pelvis_z0)))
        out.append(f"at {V:g}: up {up}/2, turns {T[0]:+4.0f} {T[1]:+4.0f} deg, slides {S[0]:+.2f} {S[1]:+.2f} m per 10 s, speed {np.mean(X):.0%} of asked" + (f", straight pay {np.mean(pay):.2f}" if pay else ""))
    print(f"{r:7s} | " + " | ".join(out), flush=True)
