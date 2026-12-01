"""A tilted ramp prop, raised above the ground, for watching a policy stand on a slope.

    from ramp import put_on_ramp
    put_on_ramp(env, deg=30)          # rebuilds env's model with the ramp; call env_reset_on_ramp after each reset

The ramp's top surface passes through the robot's start point (the ground plane is moved down below it),
so the policy's height input still means "pelvis height above where the feet are". The robot faces uphill.
"""
import mujoco
import numpy as np

import robots
import scene

RAMP_HALF = (1.2, 1.0, 0.05)     # half length (along the slope), half width, half thickness (m)


def _finished_spec(robot):
    aspec, _ = scene.build_model()
    if robot == "asimov":
        return aspec, None, None
    a, _ = robots._finish("asimov", aspec, None)
    build = {"g1": robots.build_g1_spec, "g1fast": lambda: robots.build_g1_spec(fast=True),
             "h1": robots.build_h1_spec}[robot]
    jmap = robots.H1_JOINT_MAP if robot == "h1" else None
    feet = ("left_ankle_link", "right_ankle_link") if robot == "h1" else None
    r, spec = robots._finish(robot, build(), a.model, jmap, feet)
    return spec, r.joint_map, r.foot_bodies


def put_on_ramp(env, deg=30.0, drop=0.5):
    """Rebuild env's model with a ramp tilted `deg` (uphill along +x); the ground sits `drop` m below."""
    spec, jmap, feet = _finished_spec(env.robot)
    a = np.radians(deg)
    for g in spec.geoms:
        if g.name == "floor":
            g.pos = [0.0, 0.0, -drop]
    n = np.array([-np.sin(a), 0.0, np.cos(a)])             # ramp surface normal
    spec.worldbody.add_geom(name="ramp", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(RAMP_HALF),
                            pos=list(-RAMP_HALF[2] * n), quat=[np.cos(-a / 2), 0.0, np.sin(-a / 2), 0.0],
                            rgba=[0.55, 0.45, 0.35, 1.0], friction=[1.0, 0.005, 0.0001])
    model = spec.compile()
    if jmap is None:
        env._bind(model)
    else:
        env._bind(model, joint_map=jmap, foot_bodies=feet)
    env.ramp_normal, env.ramp_deg = n, deg


def _foot_dists(env):
    m, d, n = env.model, env.data, env.ramp_normal
    return np.array([n @ d.geom_xpos[g] - m.geom_size[g][0] for side in env.foot_geoms for g in side])


def env_reset_on_ramp(env, seed=None):
    """Reset, tilt the ankles so the feet lie flat on the ramp, and set the robot down on it."""
    env.reset(seed=seed)
    m, d = env.model, env.data
    ank = [scene.POLICY_JOINTS.index("left_ankle_pitch_joint"), scene.POLICY_JOINTS.index("right_ankle_pitch_joint")]
    for side, j in enumerate(ank):                          # each foot: pick the ankle direction that lays it flat
        q0, best = d.qpos.copy(), None
        for s in (+1, -1):
            d.qpos[:] = q0
            d.qpos[env.pol_qadr[j]] += s * np.radians(env.ramp_deg)
            mujoco.mj_kinematics(m, d)
            spread = np.ptp(_foot_dists(env)[4 * side:4 * side + 4])
            if best is None or spread < best[0]:
                best = (spread, d.qpos.copy())
        d.qpos[:] = best[1]
    mujoco.mj_kinematics(m, d)
    d.qpos[2] += (0.001 - _foot_dists(env).min()) / env.ramp_normal[2]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    return env._obs(reset=True)
