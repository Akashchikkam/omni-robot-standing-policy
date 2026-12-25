"""§5.91 Can a robot shift its own weight far enough? Policy standing + the same sideways roll added to both hips / ankles, slowly
growing for 3 s; harness only holds it upright and at height (no sideways push). Best balance point reached, goal = 100 %, lift at 70 %.
    .venv/bin/python scripts/diag/can_shift.py runs/ppo_step_v5 n1"""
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
hip = [J.index(f"{s}_hip_roll_joint") for s in ("left", "right")]
ank = [J.index(f"{s}_ankle_roll_joint") for s in ("left", "right")]
out = []
for H in (1.0, 0.0):
    e = make(robot, cfg, H)
    e.set_step_motion(True, True, own_shift=True)
    e.WEIGHT_FIRST = 9.0                                    # never lift: only the shift is tested
    r = None                                                # least roll that reaches the lift point with both feet down
    for hs in ((1, 1), (1, -1)):
        for as_ in ((0, 0), (1, 1), (1, -1)):
            e.set_command([0, 0, 0], stepping=False)
            obs, goal = e.reset(seed=0)[0], None
            for t in range(200):
                if t == 30:
                    e.set_command([0, 0, 0], stepping=True)
                a, deg = np.array(act(obs), np.float32), 12.0 * max(0, t - 50) / 150
                if r and deg >= r[0]:
                    break
                a[hip] += np.radians(deg) / 0.25 * np.array(hs); a[ank] += np.radians(deg) / 0.25 * np.array(as_)
                obs, _, term, _, _ = e.step(a)
                if term:
                    break
                if t == 40:
                    goal = abs(e.sway()[0])                 # fixed: measured on the feet as they stood
                if t > 50 and abs(e._balance_side()) > 0.7 * goal and e._foot_contacts().all():
                    r = (deg, hs, as_); break
    out.append(f"{'held upright' if H else 'no support'}: " + (f"{r[0]:.1f} deg of roll (hips {r[1]}, ankles {r[2]})" if r else "never reached"))
print(f"{robot:9s} reaches the lift point with | " + " | ".join(out), flush=True)
