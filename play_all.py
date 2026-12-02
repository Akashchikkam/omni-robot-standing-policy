"""Watch ONE policy run on every robot at once, side by side in one viewer. On macOS run with mjpython:

    .venv/bin/mjpython play_all.py runs/one_student_v3_backup --push-every 3 --push-speed 0.6

Each robot has its own physics (exactly the same env as play.py / the exams, so nothing interacts);
the viewer shows one combined scene that copies every robot's pose each step. Shoves show as red arrows.
Each robot resets on its own when it falls (or after 20 s); the terminal prints falls per robot.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import scene
from policy import load_policy
from stand_env import AsimovStandEnv

ROBOTS = ["asimov", "g1", "h1", "r1", "h1_2", "h2"]
LABEL = {"asimov": "Asimov", "g1": "G1", "h1": "H1", "r1": "R1*", "h1_2": "H1-2*", "h2": "H2*"}


def robot_spec(name):
    from robots import build_g1_spec, build_h1_spec, build_holdout_spec
    if name == "asimov":
        return scene.build_spec()
    if name == "g1":
        return build_g1_spec()
    if name == "h1":
        return build_h1_spec()
    return build_holdout_spec(name)


def combined_scene(names, gap):
    """One render-only model: a floor plus every robot (prefixed r0_, r1_, ...) in a row along y."""
    world = mujoco.MjSpec()
    world.visual.headlight.ambient = [0.5, 0.5, 0.5]       # bright, even light from the camera
    world.visual.headlight.diffuse = [0.7, 0.7, 0.7]
    world.visual.headlight.specular = [0.2, 0.2, 0.2]
    span = (len(names) - 1) * gap
    for y in (-1.0, span / 2, span + 1.0):                 # overhead lights along the row of robots
        world.worldbody.add_light(pos=[1.5, y, 5], dir=[-0.3, 0, -1], diffuse=[0.6, 0.6, 0.6],
                                  castshadow=(y == span / 2))
    tex = world.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                            rgb1=[0.55, 0.65, 0.75], rgb2=[0.4, 0.5, 0.6], width=300, height=300)
    world.add_material(name="grid", textures=["", "grid"], texrepeat=[5, 5], reflectance=0.2)
    world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    for i, n in enumerate(names):
        child = robot_spec(n)
        for g in list(child.worldbody.geoms):          # drop each robot's own floor
            child.delete(g)
        for lt in list(child.worldbody.lights):
            child.delete(lt)
        for k in list(child.keys):
            child.delete(k)
        frame = world.worldbody.add_frame(pos=[0, i * gap, 0])
        world.attach(child, prefix=f"r{i}_", frame=frame)
    return world.compile()


def joint_links(m, cm, prefix):
    """(env qpos slice, combined qpos slice) per joint, matched by body name (free joints may be unnamed)."""
    sizes = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}
    out = []
    for k in range(m.njnt):
        b = m.jnt_bodyid[k]
        cb = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, prefix + m.body(b).name)
        ck = cm.body_jntadr[cb] + (k - m.body_jntadr[b])
        size = sizes.get(m.jnt_type[k], 1)
        out.append((m.jnt_qposadr[k], cm.jnt_qposadr[ck], size))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--robots", nargs="+", default=ROBOTS)
    ap.add_argument("--push-every", type=float, default=3.0, help="shove each robot every N s (0 = no shoves)")
    ap.add_argument("--push-speed", type=float, default=0.6)
    ap.add_argument("--gap", type=float, default=1.4, help="distance between robots (m)")
    args = ap.parse_args()

    act, name, cfg = load_policy(args.run_dir)
    kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1), feel=cfg.get("feel", False),
              priv=cfg.get("priv", False), joint_limits=cfg.get("joint_limits"))
    envs = [AsimovStandEnv(robot=r, push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], **kw)
            for r in args.robots]
    cm = combined_scene(args.robots, args.gap)
    cd = mujoco.MjData(cm)
    links = [joint_links(e.model, cm, f"r{i}_") for i, e in enumerate(envs)]
    obs = [e.reset(seed=i)[0] for i, e in enumerate(envs)]
    dt = envs[0].model.opt.timestep * 4
    every = int(args.push_every / dt) if args.push_every else 0
    rng = np.random.default_rng(0)
    arrows = [None] * len(envs)            # (dv, steps left)
    falls = {r: 0 for r in args.robots}
    full = {r: 0 for r in args.robots}
    print("robots (left to right along +y):", ", ".join(LABEL.get(r, r) for r in args.robots), "  (* = never trained on)")

    with mujoco.viewer.launch_passive(cm, cd) as viewer:
        viewer.cam.lookat[:] = [0, (len(envs) - 1) * args.gap / 2, 0.8]
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.2 * len(envs) * args.gap / 2 + 2, -12, 180
        while viewer.is_running():
            t0 = time.time()
            for i, e in enumerate(envs):
                if every and e.steps > 0 and e.steps % every == 0:
                    ang = rng.uniform(0, 2 * np.pi)
                    dv = args.push_speed * np.array([np.cos(ang), np.sin(ang)])
                    e.data.qvel[0:2] += dv
                    e.last_push_step = e.steps
                    arrows[i] = (dv, int(0.6 / dt))
                obs[i], _, term, trunc, info = e.step(act(obs[i]))
                if term or trunc:
                    r = args.robots[i]
                    if info["fell"]:
                        falls[r] += 1
                    else:
                        full[r] += 1
                    print(f"{LABEL.get(r, r):7} " + ("fell after %.1f s" % (e.steps * dt) if info["fell"] else "20 s done")
                          + "   | falls: " + "  ".join(f"{LABEL.get(k, k)} {falls[k]}/{falls[k] + full[k]}"
                                                     for k in args.robots), flush=True)
                    obs[i] = e.reset()[0]
                    arrows[i] = None
                for a, b, n in links[i]:
                    cd.qpos[b:b + n] = e.data.qpos[a:a + n]
                cd.qpos[links[i][0][1] + 1] += i * args.gap      # free joint y: move into this robot's lane
            mujoco.mj_kinematics(cm, cd)
            viewer.user_scn.ngeom = 0
            for i, e in enumerate(envs):
                if arrows[i] is None or arrows[i][1] <= 0:
                    continue
                dv, left = arrows[i]
                arrows[i] = (dv, left - 1)
                p = e.data.qpos[0:3].copy()
                p[1] += i * args.gap
                g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                    np.array([1, 0.1, 0.1, 1], dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, p - np.r_[dv, 0] * 0.8, p)
                viewer.user_scn.ngeom += 1
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
