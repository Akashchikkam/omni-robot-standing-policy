"""§5.97 Is the walking table itself right? Harness 1, speed 0.1: table alone (policy silent) vs with the policy; also the joint swing reached.
    .venv/bin/python -u scripts/diag/walk_table_only.py runs/ppo_step_v8 asimov"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot = sys.argv[2]
for name, k, shift in (("table alone", 0.0, True), ("table alone, fixed rhythm", 0.0, False), ("with policy", 1.0, True), ("policy at half", 0.5, True)):
    e = make(robot, cfg, 1.0)
    e.set_walk_table(True)
    if not shift:
        e.weight_first = False
    e.set_command([0, 0, 0], stepping=False)
    obs, t, term, gone, hip, slip, hold = e.reset(seed=0)[0], 0, False, 0.0, [], [], 0
    e.max_steps = 10 ** 6
    J, SD = e._flex_idx()["hip_pitch"], np.array([1.0, -1.0])
    u = np.sqrt(9.81 * e.pelvis_z0)
    while t < 500 and not term:
        if t == 100:
            e.set_command([0.1, 0, 0], stepping=True)
        fp = e.foot_pos.copy()
        obs, _, term, _, _ = e.step(k * np.array(act(obs), np.float32)); t += 1
        if t > 150:
            gone += e._body_velocity()[0] * u * 0.02
            hip.append(-SD * e.sign[J] * (e.data.qpos[e.pol_qadr[J]] - e.q_default[e.pol_qadr[J]]))
            c = e._foot_contacts()
            R = e.data.xmat[1].reshape(3, 3)[:2, 0]
            slip.append((((e.foot_pos - fp) @ R) * c).sum() / max(c.sum(), 1))
            hold += e._hold is not None
    n = max(1, len(hip))
    h = np.degrees(np.array(hip)) if hip else np.zeros((1, 2))
    print(f"{robot:7s} {name:26s} | {'fell' if term else 'up'} | went {gone:+.2f} of {0.1 * u * n * 0.02:.2f} m | feet slid on the floor {np.sum(slip):+.2f} m | "
          f"steps {e._steps_made}/{e._steps_asked} | rhythm waiting {100 * hold / n:.0f} % | hip swing L {h[:, 0].min():.0f}..{h[:, 0].max():.0f} R {h[:, 1].min():.0f}..{h[:, 1].max():.0f} deg", flush=True)
