"""§5.94 Fix test: does it help to swing the lifted foot outward so it lands where it stood? No support, no training, 5 starts, 2 s
standing + 6 s stepping. gain = how much of the missing foot distance the lifting leg's hip roll makes up (0 = as in v7).
    .venv/bin/python -u scripts/diag/foot_width.py runs/ppo_step_v7 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, N, SECS = sys.argv[2], 5, 6
e = make(robot, cfg, 0.0)
e.init_noise = 0.02
base = type(e).step_table
hip = [e._roll_idx()[0], e._roll_idx()[2]]
MAX = np.radians(20.0)


def width():
    R = e.data.xmat[1].reshape(3, 3)
    h = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
    d = e.data.xpos[e.foot_bodies[0]][:2] - e.data.xpos[e.foot_bodies[1]][:2]
    return float(d @ np.array([-h[1], h[0]]))


for gain in (0.0, 0.5, 1.0, 1.5):
    W0 = [0.0]
    out = [0.0]

    def table():
        o = base(e)
        sw = e._swing() if e._moving() and e._hold is None else np.zeros(2, bool)
        want = np.clip(gain * (W0[0] - width()) / (0.9 * e.pelvis_z0), 0.0, MAX) if sw.any() else 0.0
        out[0] += np.clip(want - out[0], -0.06, 0.06)              # smooth
        for i, s in ((0, 1.0), (1, -1.0)):                         # + = foot to the left of the body, for both legs
            if sw[i]:
                o[hip[i]] += s * out[0]
        return o

    e.step_table = table
    up, made, asked, land = [], 0, 0, []
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, prev = e.reset(seed=seed)[0], 0, False, np.zeros(2, bool)
        W0[0], out[0], e.max_steps = width(), 0.0, 10 ** 6
        while t < (2 + SECS) * 50 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            obs, _, term, _, _ = e.step(act(obs)); t += 1
            sw = e._swing() if t > 100 else prev
            if (prev & ~sw).any() and not term:
                land.append(100 * width() / (100 * W0[0]))
            prev = sw
        if t > 100:
            up.append(t / 50 - 2 if term else SECS); made += e._steps_made; asked += e._steps_asked
    print(f"{robot:9s} gain {gain:3.1f} | up {np.mean(up):4.1f} of {SECS} s | whole {sum(u >= SECS for u in up)}/{len(up)} | steps {made}/{asked} | "
          f"foot lands at {100 * np.mean(land) if land else 0:.0f} % of the stand width (closest {100 * np.min(land) if land else 0:.0f} %)", flush=True)
