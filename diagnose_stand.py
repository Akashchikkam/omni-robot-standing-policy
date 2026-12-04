"""Why does a robot fall in the stand pose? Checks per robot (policy off, motors hold the stand pose):

1. balance: centre of mass vs the feet's support area (cm inside the edge; negative = outside);
2. held test: torso held in place for 1 s — do the leg motors reach their pose, or saturate (torque at limit)?
3. free fall: torso released — which way it tips, how fast, and whether it sinks (knees give) or topples.

    .venv/bin/python -u diagnose_stand.py t1 apollo op3 n1 g1 2>&1 | tee logs/diagnose_stand.log
"""
import sys

import mujoco
import numpy as np

from stand_env import AsimovStandEnv
import scene

NAMES = [j.replace("_joint", "") for j in scene.POLICY_JOINTS]


def support_margin(env):
    m, d = env.model, env.data
    pts = np.array([d.geom_xpos[g][:2] for side in env.foot_geoms for g in side])
    com = d.subtree_com[1][:2]
    # convex hull (monotone chain, counter-clockwise), then the CoM's distance to the nearest edge (+ = inside)
    P = sorted(map(tuple, pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    dist = min(cross(hull[i], hull[(i + 1) % len(hull)], com) / np.linalg.norm(hull[(i + 1) % len(hull)] - hull[i])
               for i in range(len(hull)))
    c = pts.mean(0)
    return dist, com - c, pts.max(0) - pts.min(0)


def main():
    for robot in sys.argv[1:]:
        env = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.0, task="recover")
        env.reset(seed=0)
        m, d = env.model, env.data
        mujoco.mj_forward(m, d)
        margin, off, size = support_margin(env)
        print(f"\n=== {robot}: mass {m.body_subtreemass[1]:.1f} kg, pelvis {env.pelvis_z0:.2f} m, "
              f"feet area {size[0]*100:.0f} x {size[1]*100:.0f} cm", flush=True)
        print(f"  balance: CoM {margin*100:+.1f} cm inside the support edge "
              f"(offset from feet centre: forward {off[0]*100:+.1f} cm, left {off[1]*100:+.1f} cm)", flush=True)

        # held test: freeze the free joint each step
        q0 = d.qpos[:7].copy()
        sat = np.zeros(len(env.pol_act))
        for k in range(200):
            d.qpos[:7], d.qvel[:6] = q0, 0
            mujoco.mj_step(m, d)
            lim = np.abs(m.actuator_forcerange[env.pol_act, 1])
            sat += (np.abs(d.actuator_force[env.pol_act]) > 0.98 * lim) & (lim > 0)
        err = env.valid * (d.qpos[env.pol_qadr] - env.q_default[env.pol_qadr])
        tq = np.abs(d.actuator_force[env.pol_act])
        lim = np.abs(m.actuator_forcerange[env.pol_act, 1])
        worst = np.argsort(-np.abs(err))[:3]
        print("  held 1 s: pose error (deg) " + ", ".join(f"{NAMES[i]} {np.degrees(err[i]):+.1f}" for i in worst)
              + " | load (torque / limit) " + ", ".join(
                  f"{NAMES[i]} {tq[i]:.0f}/{lim[i]:.0f} Nm" for i in np.argsort(-(tq / np.maximum(lim, 1e-6)))[:3]
                  if env.valid[i]), flush=True)
        if sat.any():
            print("  saturated (>98 % of limit, share of time): " + ", ".join(
                f"{NAMES[i]} {sat[i]/200:.0%}" for i in np.nonzero(sat)[0]), flush=True)

        # free fall
        env.reset(seed=0)
        z0 = d.qpos[2]
        for t in range(1, 151):
            _, _, term, _, _ = env.step(np.zeros(13, np.float32))
            if t in (10, 25, 50) or term:
                g = env._gravity_in_base()
                R = d.xmat[1].reshape(3, 3)
                pitch = np.degrees(np.arctan2(-g[0], -g[2]))
                roll = np.degrees(np.arctan2(g[1], -g[2]))
                print(f"  free {t*0.02:4.2f}s: pelvis {100*(d.qpos[2]-z0):+5.1f} cm, lean forward {pitch:+5.1f} deg, "
                      f"lean left {roll:+5.1f} deg, knees {np.degrees(err[[3, 9]]).round(1)} -> "
                      f"{np.degrees((env.valid*(d.qpos[env.pol_qadr]-env.q_default[env.pol_qadr]))[[3, 9]]).round(1)} deg"
                      + ("  FELL" if term else ""), flush=True)
            if term:
                break


if __name__ == "__main__":
    main()
