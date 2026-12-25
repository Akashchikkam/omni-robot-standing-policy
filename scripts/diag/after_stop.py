"""§5.96 What is wrong when the robot stops stepping and the harness lets go? Exact body, no noise, 2 s stand, 5 s step (harness at the run's end
level), then stand. 6 starts.   .venv/bin/python -u scripts/diag/after_stop.py runs/ppo_step_v8 g1fast"""
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

run, robot = sys.argv[1], sys.argv[2]
act, _, cfg = load_policy(run)
last = [l for l in open(f"logs/{Path(run).name}.log") if "per robot" in l][-1]
H = float(re.search(rf" {robot} +[0-9.]+\|[0-9.]+\|[0-9]+%\|harness ([0-9.]+)", last).group(1))
e = make(robot, cfg, max(H, 0.05))
e.init_noise = 0.02
W, off, tilt, timed, fell, W_end = [], [], [], 0, [], []
for seed in range(6):
    e.set_command([0, 0, 0], stepping=False)
    obs, e.max_steps = e.reset(seed=seed)[0], 10 ** 6
    term, t, t_go, rec = False, 0, None, False
    while t < 750 and not term:
        if t in (100, 350 + 7 * seed):                              # stop at a different moment of the stride each time
            e.set_command([0, 0, 0], stepping=t == 100)
        obs, _, term, _, _ = e.step(act(obs)); t += 1
        if t > 350 + 7 * seed and not rec and not e._moving() and (e._h_hold < 0 or e.h_now < 0.98 * e.h_s):
            rec, t_go = True, t                                     # the harness starts letting go
            W.append(100 * e._foot_width() / e._stand_w)
            o = e._com_offset() - e._com_ref
            off.append(100 * o); timed += not e._settled()
            tilt.append(np.degrees(np.arccos(np.clip(e.data.xmat[1].reshape(3, 3)[2, 2], -1, 1))))
    if term and t_go:
        fell.append((t - t_go) * 0.02)
    elif not term:
        W_end.append(100 * e._foot_width() / e._stand_w)
o = np.abs(np.array(off)).mean(0) if off else np.zeros(2)
print(f"{robot:9s} H {H:.2f} | when the harness lets go: feet {np.mean(W):3.0f} % of stand width, balance off by {o[0]:.1f} cm front-back / {o[1]:.1f} cm sideways, "
      f"tilt {np.mean(tilt):.1f} deg, not settled {timed}/{len(W)} | fell {len(fell)}/{len(W)} ({' '.join(f'{x:.1f}' for x in fell)} s later)"
      + (f" | those still up end at {np.mean(W_end):.0f} % width" if W_end else ""), flush=True)
