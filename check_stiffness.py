"""Ankle stiffness vs what gravity needs, per robot (policy off; diagnostic only).

ratio = (left + right ankle-pitch kp) / (mass x g x CoM height). Below 1 the stand pose can't hold itself even
in theory; the policy then has to balance actively with its +-0.5 rad action range on a soft spring.
Also: the largest ankle torque the policy can ask for (kp x 0.5 rad) vs the motor limit.

    .venv/bin/python -u check_stiffness.py 2>&1 | tee logs/stiffness_check.log
"""
import mujoco
import numpy as np

from stand_env import AsimovStandEnv
import scene

J = scene.POLICY_JOINTS.index
for robot in ["asimov", "g1", "h1", "n1", "berkeley", "apollo", "r1", "h1_2", "h2", "t1", "adam_lite", "op3"]:
    env = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.0, task="recover")
    env.reset(seed=0)
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    mass = m.body_subtreemass[1]
    h = d.subtree_com[1][2] - min(d.geom_xpos[g][2] for side in env.foot_geoms for g in side)
    kp = [m.actuator_gainprm[env.pol_act[J(f"{s}_ankle_pitch_joint")], 0] for s in ("left", "right")]
    lim = m.actuator_forcerange[env.pol_act[J("left_ankle_pitch_joint")], 1]
    need = mass * 9.81 * h
    print(f"{robot:10s} mass {mass:5.1f} kg  CoM {h:4.2f} m  ankle kp {kp[0]:6.1f}  ratio {sum(kp)/need:4.2f}  "
          f"max policy ankle torque {kp[0]*0.5:6.1f} / limit {lim:5.1f} Nm", flush=True)
