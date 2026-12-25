"""§5.93 Check before training: weight shift in the step table + new pay, no training, no noise. 3 starts, 2 s standing + 8 s
stepping. Steps, falls, and what each way of behaving is WORTH (discounted 0.995, falls counted, going on for ever if still up).
    .venv/bin/python -u scripts/diag/shift_table_check.py runs/ppo_step_v5 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, G = sys.argv[2], 0.995
for name, H, table in (("waits (no shift in the table)", 0.0, False), ("steps, harness", 1.0, True), ("steps, NO support", 0.0, True)):
    e = make(robot, cfg, H)
    e.set_step_motion(True, True, own_shift=True, shift_roll=table)
    e.set_step_pay(True, 10.0)
    e.init_noise = 0.02
    up, made, asked, val, roll, wait, stood = [], 0, 0, [], [], [], 0
    for seed in range(3):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, R = e.reset(seed=seed)[0], 0, False, []
        e.max_steps = 10 ** 6
        while t < 500 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            obs, r, term, _, _ = e.step(act(obs)); t += 1
            if t > 100:
                R.append(r); roll.append(abs(np.degrees(e._roll))); wait.append(e._hold is not None)
        if t <= 100:
            continue                                        # fell while standing: not about stepping
        stood += 1
        up.append(len(R) / 50); made += e._steps_made; asked += e._steps_asked
        v = float(np.sum(np.array(R) * G ** np.arange(len(R))))
        if not term:
            v += G ** len(R) * np.mean(R[-200:]) / (1 - G)
        val.append(v)
    if up:
        print(f"{robot:9s} {name:30s} up {np.mean(up):4.1f}/8 s, no fall {sum(u >= 8 for u in up)}/{stood} | steps {made}/{asked} | worth {np.mean(val):4.0f} | "
              f"roll up to {np.max(roll):.0f} deg, waits {100 * np.mean(wait):.0f} % of the time", flush=True)
    else:
        print(f"{robot:9s} {name:30s} fell while standing in all 3 starts", flush=True)
