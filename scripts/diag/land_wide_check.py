"""§5.95 Check before training: lifted foot lands near its stand width (built in), no training, no noise. 4 starts, 2 s standing + 6 s
stepping.   .venv/bin/python -u scripts/diag/land_wide_check.py runs/ppo_step_v7 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, N, SECS = sys.argv[2], 4, 6
for name, H, wide in (("no support, as in v7", 0.0, 0.0), ("no support, wide 0.5", 0.0, 0.5), ("no support, wide 0.75", 0.0, 0.75), ("no support, wide 1.0", 0.0, 1.0),
                      ("harness 0.7, wide 0.75", 0.7, 0.75)):
    e = make(robot, cfg, H)
    e.set_step_motion(True, True, own_shift=True, shift_roll=True, land_wide=wide)
    e.init_noise = 0.02
    up, made, asked, land = [], 0, 0, []
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, prev = e.reset(seed=seed)[0], 0, False, np.zeros(2, bool)
        e.max_steps = 10 ** 6
        while t < (2 + SECS) * 50 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            obs, _, term, _, _ = e.step(act(obs)); t += 1
            sw = e._swing() if t > 100 else prev
            if (prev & ~sw).any() and not term:
                land.append(100 * e._foot_width() / e._stand_w)
            prev = sw
        if t > 100:
            up.append(t / 50 - 2 if term else SECS); made += e._steps_made; asked += e._steps_asked
    print(f"{robot:9s} {name:23s} | up {np.mean(up) if up else 0:4.1f} of {SECS} s | whole {sum(u >= SECS for u in up)}/{len(up)} | steps {made}/{asked} | "
          f"foot lands at {np.mean(land) if land else 0:.0f} % of stand width", flush=True)
