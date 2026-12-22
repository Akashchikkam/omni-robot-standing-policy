"""§5.82 Does the CoM really shift over the standing foot while stepping in place under the harness?
Fits a sine to the CoM's sideways place between the feet over the stride (6 s, first 2 s skipped).
    .venv/bin/python -u scripts/diag/com_shift.py runs/ppo_walk_v1_best [robots]"""
import sys

import numpy as np

sys.path.insert(0, ".")
from policy import load_policy
from stand_env import AsimovStandEnv

act, _, cfg = load_policy(sys.argv[1])
a, sd = cfg["args"], np.array([1.0, -1.0])
robots = (sys.argv[2] if len(sys.argv) > 2 else "asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite").split(",")
for robot in robots:
    for use_policy in (False, True):
        e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                           history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                           joint_limits=cfg["joint_limits"])
        e.set_stance({robot: e.ideal_stance()})
        e.set_angle_language(True)
        e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
        e.set_walk(True, clock=bool(a.get("walk_clock")))
        e.set_step_motion(True); e.set_harness({robot: 1.0})
        e.set_command([0, 0, 0], stepping=True)
        obs, J, P, Y, term = e.reset(seed=0)[0], e._flex_idx(), [], [], False
        half = 50 * abs(e.data.xpos[e.foot_bodies[0]][1] - e.data.xpos[e.foot_bodies[1]][1])
        side = []
        for t in range(300):
            u = np.array(act(obs), copy=True) if use_policy else np.zeros(13)


            obs, _, term, _, _ = e.step(u)
            if term:
                break
            if t >= 100:
                P.append(e.phase); Y.append(100 * (e._com_offset()[1] - e._com_ref[1])); side.append(100 * e.data.xfrc_applied[1, 1] / (9.81 * e.model.body_subtreemass[1]))
        P, Y = np.array(P), np.array(Y)
        # right amount and time: toward the right foot (-) at p = 0.2 (left foot in the air), left (+) at p = 0.7
        A = np.c_[np.cos(2 * np.pi * (P - 0.7)), np.sin(2 * np.pi * (P - 0.7)), np.ones(len(P))]
        c, s, _ = np.linalg.lstsq(A, Y, rcond=None)[0]
        amp, late = np.hypot(c, s), (np.degrees(np.arctan2(s, c)) / 360) % 1.0
        late = late - 1 if late > 0.5 else late
        T = e.STRIDE_T * np.sqrt(e.pelvis_z0 / 9.81)
        need = half * (1 - 1 / np.cosh(np.sqrt(9.81 / e.pelvis_z0) * T / 4))      # natural sway of a stepping pendulum
        print(f"{robot:9s} {'with policy' if use_policy else 'no policy  '} | feet {half:4.1f} cm from middle | CoM sways +-{amp:3.1f} cm "
              f"(needs about {need:3.1f}) | {late * T:+.2f} s late (stride {T:.2f} s) | at the moment it matters {c:+.1f} cm "
              f"| harness side pull max {np.max(np.abs(side)):.0f}% of weight{' | FELL' if term else ''}", flush=True)
