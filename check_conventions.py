"""Does each robot's wiring mean the same thing as Asimov's? (diagnostic only; nothing is trained here)

For each robot in its stand pose:
  * facing: which way the knees point (= forward) in the PELVIS frame. The policy reads tilt and velocity in the
    pelvis frame, so forward must be +x and up must be +z there, as on Asimov.
  * joints: each canonical joint moved +0.15 rad (with the robot's sign); where the foot goes, in the robot's own
    forward/left/up frame. Every robot should match Asimov's direction for every joint.

    .venv/bin/python -u check_conventions.py asimov g1 h1 n1 adam_lite berkeley t1 apollo op3 2>&1 | tee logs/check_conventions.log
"""
import sys

import mujoco
import numpy as np

from stand_env import AsimovStandEnv
import scene

NAMES = [j.replace("_joint", "") for j in scene.POLICY_JOINTS]


def frame(env):
    """Robot's own forward/left/up unit vectors in the world, from its legs (knees point forward)."""
    m, d = env.model, env.data
    J = scene.POLICY_JOINTS.index
    pos = lambda j: d.xanchor[m.joint(env._jmap_raw[J(j)]).id]
    fwd = np.zeros(3)
    for s in ("left", "right"):
        hip, knee, ank = pos(f"{s}_hip_pitch_joint"), pos(f"{s}_knee_joint"), pos(f"{s}_ankle_pitch_joint")
        mid = (hip + ank) / 2
        fwd += knee - mid
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.0])
    left = np.cross(up, fwd)
    return fwd, left, up


def main():
    ref = None
    for robot in sys.argv[1:]:
        env = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.0, task="recover")
        env.reset(seed=0)
        m, d = env.model, env.data
        env._jmap_raw = env._jmap or list(scene.POLICY_JOINTS)
        mujoco.mj_kinematics(m, d)
        fwd, left, up = frame(env)
        R = d.xmat[1].reshape(3, 3)           # pelvis frame (columns = its x, y, z in the world)
        fx, fz = R.T @ fwd, R.T @ up
        ok_frame = fx[0] > 0.9 and fz[2] > 0.9
        print(f"\n=== {robot}: forward in pelvis frame ({fx[0]:+.2f},{fx[1]:+.2f},{fx[2]:+.2f}), "
              f"up ({fz[0]:+.2f},{fz[1]:+.2f},{fz[2]:+.2f})  {'OK' if ok_frame else 'MISMATCH: policy reads tilt/velocity rotated'}",
              flush=True)
        q0 = d.qpos.copy()
        feet = env.foot_bodies
        moves = []
        for i, raw in enumerate(env._jmap_raw):
            if raw is None:
                moves.append(None)
                continue
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            before = np.array([d.xpos[b].copy() for b in feet])
            d.qpos[env.pol_qadr[i]] += env.sign[i] * 0.15
            mujoco.mj_kinematics(m, d)
            after = np.array([d.xpos[b].copy() for b in feet])
            dv = (after - before).sum(0)       # combined foot motion (one foot moves)
            dv = dv - 0 * dv
            # in the robot's own frame, relative to the pelvis (pelvis fixed: qpos[0:7] unchanged)
            moves.append(np.array([dv @ fwd, dv @ left, dv @ up]) * 100)
        d.qpos[:] = q0
        if ref is None:
            ref = moves
            print("  reference directions (cm, forward/left/up per +0.15 rad):", flush=True)
            for n, mv in zip(NAMES, moves):
                print(f"    {n:18s} {mv.round(1) if mv is not None else '-'}", flush=True)
            continue
        bad = []
        for n, mv, rv in zip(NAMES, moves, ref):
            if mv is None or rv is None:
                continue
            k = int(np.argmax(np.abs(rv)))      # Asimov's main direction for this joint
            if np.abs(rv[k]) > 0.3 and np.sign(mv[k]) != np.sign(rv[k]):
                bad.append(f"{n} ({'fwd left up'.split()[k]}: Asimov {rv[k]:+.1f}, here {mv[k]:+.1f} cm)")
        print("  joints: " + ("all match Asimov" if not bad else "OPPOSITE: " + "; ".join(bad)), flush=True)


if __name__ == "__main__":
    main()
