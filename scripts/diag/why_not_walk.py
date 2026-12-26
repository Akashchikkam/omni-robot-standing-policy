"""§5.100 Why does a robot fall or not step at all when told to walk? No training, no noise, 3 starts, stand 2 s + walk 6 s at 0.1; one change at a time.
    .venv/bin/python -u scripts/diag/why_not_walk.py runs/ppo_walk_v4 talos"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
import scene
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot = sys.argv[2]
IX = [scene.POLICY_JOINTS.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")]


def go(name, stiff=1.0, force=1.0, shift=None, H=0.0, gate=None, first=False):
    e = make(robot, cfg, H)
    e.init_noise, m = 0.02, e.model
    m.actuator_gainprm[:, 0] *= stiff; m.actuator_biasprm[:, 1] *= stiff; m.actuator_biasprm[:, 2] *= np.sqrt(stiff)
    m.actuator_forcerange[:] *= force
    if shift:
        e.SHIFT_MAX = np.radians(shift)
    if gate:
        e.WEIGHT_FIRST = gate
    if first:
        u = m.body_mass[1:].sum() * 9.81 * e.pelvis_z0
        print(f"{robot:9s} BODY {m.body_mass[1:].sum():.0f} kg, pelvis {e.pelvis_z0:.2f} m | stiffness / (M g L) hip {m.actuator_gainprm[e.pol_act[IX[0]], 0] / u:.2f} knee {m.actuator_gainprm[e.pol_act[IX[1]], 0] / u:.2f} "
              f"ankle {m.actuator_gainprm[e.pol_act[IX[2]], 0] / u:.2f} side {m.actuator_gainprm[e.pol_act[IX[3]], 0] / u:.2f}", flush=True)
    up, d, made, asked, wait, prog, wid, lean, sat, n = [], [], 0, 0, 0, [], [], [], np.zeros(4), 0
    for seed in range(3):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, g = e.reset(seed=seed)[0], 0, False, 0.0
        e.max_steps, best, prev, W0 = 10 ** 6, 0.0, np.zeros(2, bool), e._stand_w
        while t < 400 and not term:
            if t == 100:
                e.set_command([0.1, 0, 0], stepping=True)
            obs, _, term, _, _ = e.step(np.array(act(obs), np.float32)); t += 1
            if t > 100:
                n += 1
                g += e._body_velocity()[0] * np.sqrt(9.81 * e.pelvis_z0) * 0.02
                goal = e.sway()[0]
                if e._hold is not None:
                    wait += 1
                    best = max(best, e._balance_side() / goal if goal else 0)
                sw = e._swing()
                if (prev & ~sw).any() and not term:
                    wid.append(100 * e._foot_width() / W0)
                prev = sw
                lim = np.maximum(np.abs(m.actuator_forcerange[e.pol_act[IX]]).max(1), 1e-9)
                sat += (np.abs(e.data.actuator_force[e.pol_act[IX]]) > 0.95 * lim) * (m.actuator_forcelimited[e.pol_act[IX]] > 0)
        R = e.data.xmat[1].reshape(3, 3)
        if term and t > 100:
            f = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
            a, b = R[:2, 2] @ f, R[:2, 2] @ np.array([-f[1], f[0]])
            lean.append(("forward" if a > 0 else "back") if abs(a) > abs(b) else ("left" if b > 0 else "right"))
        up.append(max(0, t - 100) / 50); d.append(g); prog.append(best); made += e._steps_made; asked += e._steps_asked
    s = 100 * sat / max(n, 1)
    print(f"{robot:9s} {name:27s} | up {np.mean(up):3.1f} of 6 s | went {np.mean(d):+.2f} of {0.6 * np.sqrt(9.81 * e.pelvis_z0):.2f} m | steps {made:2d}/{asked:2d} | waiting {100 * wait / max(n, 1):3.0f} %, shift reached {100 * np.mean(prog):4.0f} % | "
          f"feet land at {np.mean(wid) if wid else 0:3.0f} % width | at limit hip {s[0]:.0f} knee {s[1]:.0f} ankle {s[2]:.0f} side {s[3]:.0f} % | falls {' '.join(lean) or '-'}", flush=True)


go("as it is", first=True)
go("motors 2.5x stiffer", stiff=2.5)
go("motors 3x stronger", force=3.0)
go("stiffer and stronger", stiff=2.5, force=3.0)
go("weight shift up to 25 deg", shift=25)
go("lift at 60 % of the shift", gate=0.6)
go("harness 0.4", H=0.4)
