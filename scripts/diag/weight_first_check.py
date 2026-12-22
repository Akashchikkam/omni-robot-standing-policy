"""§5.88 Does "weight first, then lift" work? One robot, no training: 2 s standing + 8 s stepping, 3 starts.
    .venv/bin/python -u scripts/diag/weight_first_check.py runs/ppo_step_v3 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, N = sys.argv[2], 3
for name, H, pol, wf in (("harness, legs alone, OLD", 1.0, False, False), ("harness, legs alone, WEIGHT FIRST", 1.0, False, True),
                         ("harness + policy, WEIGHT FIRST", 1.0, True, True), ("no support + policy, WEIGHT FIRST", 0.0, True, True)):
    e = make(robot, cfg, H)
    e.set_step_motion(True, wf)
    e.init_noise = 0.02
    up, made, asked, side, wait = [], 0, 0, [], 0
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=not pol)          # legs alone cannot stand: support from the start
        obs, t, term, prev = e.reset(seed=seed)[0], 0, False, np.zeros(2, bool)
        e.max_steps = 10 ** 6
        half = 0.5 * np.linalg.norm(e.data.xpos[e.foot_bodies[0]][:2] - e.data.xpos[e.foot_bodies[1]][:2])
        while t < 500 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            obs, _, term, _, _ = e.step(act(obs) if pol else np.zeros(13, np.float32))
            t += 1
            sw = e._swing() & e._moving()
            for i in (0, 1):
                if sw[i] and not prev[i]:                   # balance point as the lift starts, toward the standing foot
                    side.append((-1 if i == 0 else 1) * e._balance_side() / half)
            prev = sw
            wait += bool(e._moving() and wf and e._hold is not None)
        up.append(max(0.0, t / 50 - 2) if term else 8.0)
        made += e._steps_made; asked += e._steps_asked
    print(f"{robot:9s} {name:35s} up {np.mean(up):4.1f}/8 s, no fall {sum(u >= 8 for u in up)}/{N} | steps {made}/{asked} | balance point at the lift: "
          + (f"{100 * np.mean(side):+4.0f} % of the way to the standing foot (worst {100 * np.min(side):+.0f})" if side else "never lifted") + f" | waited {wait / 50 / N:.1f} s", flush=True)
