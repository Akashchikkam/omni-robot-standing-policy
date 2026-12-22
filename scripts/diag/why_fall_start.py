"""§5.87b Is it the FIRST step, or the stepping itself? No support, 5 starts, up to 8 s. Prints steps made and fall direction.
    .venv/bin/python -u scripts/diag/why_fall_start.py runs/ppo_step_v3 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, N = sys.argv[2], 5
e = make(robot, cfg, 0.0)
e.init_noise = 0.02
B = e.STEP_BEND
for name, first, ramp, scale, table in (("as trained (left foot first)", 0.0, 0, 1, True), ("right foot first", 0.5, 0, 1, True),
                                        ("lift grows slowly over 4 s", 0.0, 4, 1, True), ("half lift", 0.0, 0, 0.5, True),
                                        ("step table off", 0.0, 0, 1, False)):
    up, made, asked, lean, com1 = [], 0, 0, [], []
    e.set_step_motion(table)
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term = e.reset(seed=seed)[0], 0, False
        e.max_steps = 10 ** 6
        half = 0.5 * np.linalg.norm(e.data.xpos[e.foot_bodies[0]][:2] - e.data.xpos[e.foot_bodies[1]][:2])
        while t < 500 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
                e.phase = first
            e.STEP_BEND = B * scale * (min(1.0, max(0.0, (t - 100) / (50 * ramp))) if ramp else 1.0)
            obs, _, term, _, _ = e.step(act(obs))
            t += 1
            if t == 100 + int(0.2 * e.STRIDE_T * np.sqrt(e.pelvis_z0 / 9.81) * 50):          # middle of the first lift
                com1.append(((e._com_offset() - e._com_ref)[1] * 100, e.sway()[0] * 100))
        up.append(max(0.0, t / 50 - 2) if term else 8.0)
        made += e._steps_made; asked += e._steps_asked
        if term:
            R = e.data.xmat[1].reshape(3, 3); h = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
            f, l = R[:2, 2] @ h, R[:2, 2] @ np.array([-h[1], h[0]])
            lean.append(("forward" if f > 0 else "back") if abs(f) > abs(l) else ("left" if l > 0 else "right"))
    c = np.mean(com1, 0) if com1 else (np.nan, np.nan)
    print(f"{robot:7s} {name:30s} up {np.mean(up):4.1f}/8 s | no fall {sum(u >= 8 for u in up)}/{N} | steps {made}/{asked} | falls to: {', '.join(lean) or '-'} | "
          f"CoM in the first lift {c[0]:+.1f} cm, should be {c[1]:+.1f} (half stance {100 * half:.0f})", flush=True)
