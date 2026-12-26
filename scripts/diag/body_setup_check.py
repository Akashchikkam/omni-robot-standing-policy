"""§5.101 The three setup rules before training: as it is (with --before) / with the rules. No support, 3 starts: stand 10 s; stand 2 s, walk 6 s at 0.1, stand 2 s.
    .venv/bin/python -u scripts/diag/body_setup_check.py runs/ppo_walk_v4 h1,talos"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
import scene
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
IX = [scene.POLICY_JOINTS.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")]


def go(robot, name, setup):
    e = make(robot, {**cfg, "args": {**cfg["args"], "body_setup": setup}}, 0.0)
    e.init_noise, m = 0.02, e.model
    up, d, made, asked, stop, st = [], [], 0, 0, 0, []
    for seed in range(3):
        e.max_steps = 10 ** 6
        e.set_command([0, 0, 0], stepping=False)
        obs = e.reset(seed=seed)[0]
        for t in range(500):
            obs, _, term, _, _ = e.step(np.array(act(obs), np.float32))
            if term:
                break
        st.append((t + 1) / 50)
        obs, t, term, g = e.reset(seed=seed)[0], 0, False, 0.0
        while t < 500 and not term:
            if t == 100:
                e.set_command([0.1, 0, 0], stepping=True)
            if t == 400:
                made += e._steps_made; asked += e._steps_asked
                e.set_command([0, 0, 0], stepping=False)
            obs, _, term, _, _ = e.step(np.array(act(obs), np.float32)); t += 1
            if 100 < t <= 400:
                g += e._body_velocity()[0] * np.sqrt(9.81 * e.pelvis_z0) * 0.02
        if t < 400:
            made += e._steps_made; asked += e._steps_asked
        up.append(max(0, min(t, 400) - 100) / 50); d.append(g); stop += not term
    u = m.body_mass[1:].sum() * 9.81 * e.pelvis_z0
    k = " ".join(f"{m.actuator_gainprm[e.pol_act[i], 0] / u:.2f}" for i in IX)
    print(f"{robot:10s} {name:15s} | stiffness {k} | feet {100 * e._stand_w / e.pelvis_z0:2.0f} % | stands {np.mean(st):4.1f} of 10 s | walks {np.mean(up):3.1f} of 6 s | "
          f"went {np.mean(d):+.2f} of {0.6 * np.sqrt(9.81 * e.pelvis_z0):.2f} m | steps {made:2d}/{asked:2d} | up at the end {stop}/3", flush=True)


for robot in sys.argv[2].split(","):
    for name, setup in (("as it is", False), ("all three rules", True)) if "--before" in sys.argv else (("all three rules", True),):
        go(robot, name, setup)
