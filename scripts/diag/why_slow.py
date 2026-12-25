"""§5.98 Why does it walk at half the asked speed? No support, no noise, 3 starts, 8 s. (a) every checkpoint at speed 0 and 0.1: did training still
improve it? (b) the last policy with a longer stride in the table, or a bigger command. Also how much of the table's hip swing is reached, feet sliding, pay.
    .venv/bin/python -u scripts/diag/why_slow.py runs/ppo_walk_v3 asimov"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

run, robot = sys.argv[1], sys.argv[2]
cfg = load_policy(run)[2]


def go(name, act, v, gain=1.0):
    e = make(robot, cfg, 0.0)
    e.init_noise, base = 0.02, type(e).stride
    e.stride = lambda: gain * base(e)
    J, SD = e._flex_idx()["hip_pitch"], np.array([1.0, -1.0])
    J3 = np.array([J, e._flex_idx()["ankle_pitch"]])
    u, dist, up, slip, hip, pay, wait, lean, corr = np.sqrt(9.81 * e.pelvis_z0), [], [], [], [], [], [], [], []
    for seed in range(3):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, gone = e.reset(seed=seed)[0], 0, False, 0.0
        e.max_steps = 10 ** 6
        while t < 500 and not term:
            if t == 100:
                e.set_command([v, 0, 0], stepping=True)
            fp = e.foot_pos.copy()
            a = np.array(act(obs), np.float32)
            obs, r, term, _, _ = e.step(a); t += 1
            if t > 100:
                gone += e._body_velocity()[0] * u * 0.02
                R, c = e.data.xmat[1].reshape(3, 3), e._foot_contacts()
                slip.append((((e.foot_pos - fp) @ R[:2, 0]) * c).sum() / max(c.sum(), 1))
                q = -SD * e.sign[J] * (e.data.qpos[e.pol_qadr[J]] - e.q_default[e.pol_qadr[J]])
                hip.append((q[0] - q[1], (e.stride() + 0.5 * e.step_bend()) @ np.array([1, -1.0])))
                corr.append((-SD * 0.25 * a[J]) @ np.array([1, -1.0]))
                pay.append(r); wait.append(e._hold is not None); lean.append(np.degrees(np.arcsin(R[0, 2] * R[0, 0] + R[1, 2] * R[1, 0])))
        dist.append(gone); up.append(t / 50 - 2)
    h = np.array(hip)
    k = lambda x: np.polyfit(h[:, 1], x, 1)[0] if h[:, 1].std() > 1e-6 else 0
    print(f"{robot:6s} {name:24s} v {v:.2f} | up {np.mean(up):3.1f} | went {np.mean(dist):+.2f} of {v * u * 8:.2f} m | slid {np.sum(slip) / 3:+.2f} m | hip swing reached {100 * k(h[:, 0]):3.0f} % of the table, "
          f"policy adds {100 * k(np.array(corr)):+4.0f} % | waits {100 * np.mean(wait):2.0f} % | lean {np.mean(lean):+.1f} deg | pay {np.mean(pay):.2f}", flush=True)


for c in ("ckpt_00500000", "ckpt_01000000", "ckpt_01500000", ""):
    act = load_policy(f"{run}/{c}".rstrip("/"))[0]
    for v in (0.0, 0.1):
        go(c or "final", act, v)
for g in (1.5, 2.0, 2.5):
    go(f"final, stride x{g}", act, 0.1, g)
go("final, faster command", act, 0.2)
