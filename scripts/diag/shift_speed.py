"""§5.93 How fast should the table shift the weight? No support, no training, 3 starts: seconds up / steps made per speed and top angle.
    .venv/bin/python -u scripts/diag/shift_speed.py runs/ppo_step_v5 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot = sys.argv[2]
e = make(robot, cfg, 0.0)
e.set_step_motion(True, True, own_shift=True, shift_roll=True)
e.init_noise = 0.02
for rate in (0.05, 0.1, 0.2, 0.4):
    out = []
    for gate in (0.5, 0.7, 0.9):
        e.SHIFT_RATE, e.WEIGHT_FIRST, up, made = rate, gate, [], 0
        for seed in range(3):
            e.set_command([0, 0, 0], stepping=False)
            obs, t, term = e.reset(seed=seed)[0], 0, False
            e.max_steps = 10 ** 6
            while t < 400 and not term:
                if t == 50:
                    e.set_command([0, 0, 0], stepping=True)
                obs, _, term, _, _ = e.step(act(obs)); t += 1
            up.append(max(0, t - 50) / 50); made += e._steps_made
        out.append(f"lift at {100 * gate:.0f} %: {np.mean(up):.1f} s, {made} steps")
    print(f"{robot:7s} speed {rate:4.2f} | " + " | ".join(out), flush=True)
