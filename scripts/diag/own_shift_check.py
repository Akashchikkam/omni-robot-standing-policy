"""§5.91 Harness without the sideways push while waiting. 3 starts, 2 s standing + 8 s stepping, harness on. Is the wait safe
(no falls), does the harness no longer do the shift, and does a robot step once the shift is there (4.5 deg of roll added by hand)?
    .venv/bin/python -u scripts/diag/own_shift_check.py runs/ppo_step_v5 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
import scene
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, J = sys.argv[2], scene.POLICY_JOINTS
roll = [J.index(f"{s}_{j}_roll_joint") for s in ("left", "right") for j in ("hip", "ankle")]
for name, hand in (("policy alone does the shift", 0), ("shift by hand, roll one way", 1), ("shift by hand, other way", -1)):
    up, made, asked, bal = [], 0, 0, []
    e = make(robot, cfg, 1.0)
    e.set_step_motion(True, True, own_shift=True)
    e.init_noise, add = 0.02, 0.0
    for seed in range(3):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, add = e.reset(seed=seed)[0], 0, False, 0.0
        e.max_steps = 10 ** 6
        while t < 500 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            a = np.array(act(obs), np.float32)
            if hand:                                         # lean toward the standing foot while waiting, else let go
                want = np.radians(8.0) / 0.25 * (0 if e._hold is None or t < 100 else 1 if e._hold == 0 else -1)
                add += np.clip(want - add, -0.06, 0.06)
                a[roll] += hand * add
            obs, _, term, _, _ = e.step(a); t += 1
            if t > 100 and e._hold is not None:
                bal.append(100 * e._balance_side() / e.sway()[0])
        up.append(t >= 500); made += e._steps_made; asked += e._steps_asked
    print(f"{robot:9s} {name:28s} no fall {sum(up)}/3 | steps {made}/{asked} | shift while waiting: mean {np.mean(bal) if bal else 0:.0f} %, best {np.max(bal) if bal else 0:.0f} % (needs 70)", flush=True)
