"""§5.100 One rule for the motors: every robot gets Asimov's stiffness and damping in body units (kp / (M g L), kd / (M g L sqrt(L / g))), x a factor.
Torque limits stay the robot's own. No training, no support, 3 starts: stand 2 s, walk 6 s at 0.1, stand 2 s.
    .venv/bin/python -u scripts/diag/same_stiffness.py runs/ppo_walk_v4 h1,talos"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
import scene
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
JN = [j.replace("left_", "").replace("right_", "").replace("_joint", "") for j in scene.POLICY_JOINTS]


def units(e):
    M, L = e.model.body_mass[1:].sum(), e.pelvis_z0
    return M * 9.81 * L, M * 9.81 * L * np.sqrt(L / 9.81)


ref = make("asimov", cfg, 0.0)
uk, ud = units(ref)
KP = {j: ref.model.actuator_gainprm[a, 0] / uk for j, a in zip(JN, ref.pol_act)}
KD = {j: -ref.model.actuator_biasprm[a, 2] / ud for j, a in zip(JN, ref.pol_act)}


def go(robot, name, f, stance=None):
    e = make(robot, cfg, 0.0)
    if stance:
        e.set_stance({robot: {**e.ideal_stance(), **stance}})
    e.init_noise, m = 0.02, e.model
    uk, ud = units(e)
    if f:
        for j, a, ok in zip(JN, e.pol_act, e.valid):
            if ok:
                m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = f * KP[j] * uk, -f * KP[j] * uk, -np.sqrt(f) * KD[j] * ud
    up, d, made, asked, stood, stop, sat = [], [], 0, 0, 0, 0, 0
    for seed in range(3):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, g = e.reset(seed=seed)[0], 0, False, 0.0
        e.max_steps = 10 ** 6
        while t < 500 and not term:
            if t == 100:
                e.set_command([0.1, 0, 0], stepping=True); stood += 1
            if t == 400:
                made += e._steps_made; asked += e._steps_asked
                e.set_command([0, 0, 0], stepping=False)
            obs, _, term, _, _ = e.step(np.array(act(obs), np.float32)); t += 1
            if 100 < t <= 400:
                g += e._body_velocity()[0] * np.sqrt(9.81 * e.pelvis_z0) * 0.02
        if t < 400:
            made += e._steps_made; asked += e._steps_asked
        up.append(max(0, min(t, 400) - 100) / 50); d.append(g); stop += not term
    k = [m.actuator_gainprm[e.pol_act[JN.index(j)], 0] / uk for j in ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")]
    print(f"{robot:10s} {name:22s} | stiffness {' '.join(f'{x:.2f}' for x in k)} | stood {stood}/3 | walks {np.mean(up):3.1f} of 6 s | went {np.mean(d):+.2f} of {0.6 * np.sqrt(9.81 * e.pelvis_z0):.2f} m | "
          f"steps {made:2d}/{asked:2d} | up at the end {stop}/3", flush=True)


for robot in sys.argv[2].split(","):
    go(robot, "as it is", 0)
    go(robot, "Asimov's x 0.7", 0.7)
    go(robot, "Asimov's x 1", 1.0)
    if robot == "berkeley":
        for r in (4, 7, 10):
            go(robot, f"feet in {r} deg", 0, {"hip_roll": -np.radians(r), "ankle_roll": np.radians(r)})
