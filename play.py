"""Watch the policy in the MuJoCo viewer. On macOS run with mjpython:

    .venv/bin/mjpython play.py runs/stand_v1          # trained policy
    .venv/bin/mjpython play.py --pd-only               # no policy, PD only (falls)

Push the robot yourself: double-click a body part to select it, then hold
Ctrl and right-drag to apply a force. Random pushes also happen every few seconds.
The episode resets itself when the robot falls or after 20 s.
"""
import argparse
import json
import time

import mujoco
import mujoco.viewer
import numpy as np

from stand_env import AsimovStandEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="runs/stand_v1")
    ap.add_argument("--pd-only", action="store_true")
    ap.add_argument("--no-pushes", action="store_true")
    ap.add_argument("--robot", help="body to run on (default: the one the run trained on)")
    ap.add_argument("--push-speed", type=float, default=0.6, help="max random push, m/s")
    ap.add_argument("--slope", type=float, default=0.0, help="tilt the floor by this many degrees (robot faces uphill)")
    ap.add_argument("--ramp", type=float, default=0.0, help="stand on a raised ramp prop tilted this many degrees")
    ap.add_argument("--no-limit", action="store_true", help="no 20 s episode limit: run until it falls")
    ap.add_argument("--walk", default="", help="walking policies: command 'forward,sideways,turn' in m/s, m/s, rad/s, "
                    "e.g. '0.3,0,0' (converted to body units); default stand still")
    ap.add_argument("--foot-level", type=float, default=0.0, help="built-in foot levelling gain (§5.59), e.g. 0.1")
    ap.add_argument("--gravity", type=float, default=1.0, help="gravity as a multiple of Earth's (e.g. 0.5, 1.5)")
    ap.add_argument("--push-every", type=float, default=0.0,
                    help="shove every N seconds at full --push-speed, random direction (0 = random small shoves)")
    args = ap.parse_args()

    limit, robot, obs_kw, cfg = 1.0, args.robot or "asimov", {}, {}
    if args.pd_only:
        act = lambda o: np.zeros(13)
    else:
        from policy import load_policy
        act, name, cfg = load_policy(args.run_dir)
        limit = cfg["action_limit"]
        obs_kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
                      feel=cfg.get("feel", False), priv=cfg.get("priv", False),
                      joint_limits=cfg.get("joint_limits"))
        robot = args.robot or cfg.get("robot", "asimov")
        if robot == "mixed" or "," in robot:
            robot = "asimov"  # trained on several bodies; pick one with --robot
        print("loaded", name, cfg)
    env = AsimovStandEnv(push_prob=0.0 if (args.no_pushes or args.push_every) else 0.005,
                         push_speed=args.push_speed, init_noise=0.0, action_limit=limit, robot=robot,
                         **obs_kw)
    if cfg.get("args", {}).get("body_setup"):                 # the run's setup rules (§5.101)
        env.set_body_setup(True)
    if cfg.get("args", {}).get("stance"):                     # the run's own stand pose (§5.50)
        env.set_stance(json.loads(cfg["args"]["stance"]))
    if cfg.get("args", {}).get("angle_language") and robot not in json.loads(cfg["args"].get("stance") or "{}"):
        env.set_stance({**env.stance, robot: env.ideal_stance()})   # new method on a robot it never saw: its ideal pose
        print(f"{robot}: ideal stand pose computed from the model (knee 17 deg, CoM over the soles)")
    if cfg.get("args", {}).get("cmd_scale"):                 # the run's stiffness-scaled command range (§5.64)
        env.set_cmd_scale(True)
    if cfg.get("args", {}).get("angle_language"):            # the run's common angle language (§5.60)
        env.set_angle_language(True)
    if cfg.get("args", {}).get("walk"):                       # §5.77 walking policy: its command
        env.set_walk(True, clock=bool(cfg["args"].get("walk_clock")))
        vx, vy, wz = (float(x) for x in (args.walk or "0,0,0").split(","))
        L = env.pelvis_z0
        env.set_command([vx / np.sqrt(9.81 * L), vy / np.sqrt(9.81 * L), wz * np.sqrt(L / 9.81)])
        print(f"walking command {vx} m/s forward, {vy} m/s sideways, {wz} rad/s turn")
    if args.foot_level or cfg.get("args", {}).get("foot_level"):   # built-in foot levelling (§5.59)
        env.set_foot_level(args.foot_level or cfg["args"]["foot_level"], float(str(cfg.get("args", {}).get("foot_cap") or "0.5").split(":")[-1]),
                           bool(cfg.get("args", {}).get("foot_level_roll")))
    env.model.opt.gravity[2] = -9.81 * args.gravity
    if args.no_limit:
        env.max_steps = 10 ** 12
    if args.slope:
        h = np.radians(args.slope) / 2                     # rotate the floor plane about y: uphill ahead of the robot
        env.model.geom_quat[env.floor_id] = [np.cos(h), 0.0, -np.sin(h), 0.0]

    if args.ramp:
        from ramp import put_on_ramp, env_reset_on_ramp
        put_on_ramp(env, args.ramp)
        env.model.opt.gravity[2] = -9.81 * args.gravity
        reset = lambda: env_reset_on_ramp(env)
    else:
        reset = lambda: env.reset()[0]
    obs = reset()
    dt = env.model.opt.timestep * 4
    rng = np.random.default_rng(0)
    every = int(args.push_every / dt) if args.push_every else 0
    arrow = {"dv": None, "left": 0, "n_log": 0}

    def show_push(viewer, dv):
        """Print the shove and draw a red arrow at the pelvis (in the shove direction) for 0.6 s."""
        print(f"  shove {np.linalg.norm(dv):.2f} m/s at t={env.steps * dt:.1f} s", flush=True)
        arrow["dv"], arrow["left"] = dv.copy(), int(0.6 / dt)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -15, 135
        while viewer.is_running():
            t0 = time.time()
            if every and env.steps > 0 and env.steps % every == 0:      # scheduled full-strength shove
                ang = rng.uniform(0, 2 * np.pi)
                dv = args.push_speed * np.array([np.cos(ang), np.sin(ang)])
                env.data.qvel[0:2] += dv
                env.last_push_step = env.steps
                show_push(viewer, dv)
            obs, _, term, trunc, info = env.step(act(obs))
            log = getattr(env, "push_log", [])
            if len(log) > arrow["n_log"]:                                # a random shove happened inside step()
                show_push(viewer, log[-1][1])
            arrow["n_log"] = len(log)
            if term or trunc:
                print(f"fell after {env.steps * dt:.1f} s" if info["fell"] else "20 s episode done", "- resetting",
                      flush=True)
                obs = reset()
                arrow["n_log"], arrow["left"] = 0, 0
            viewer.user_scn.ngeom = 0
            if arrow["left"] > 0:
                arrow["left"] -= 1
                p = env.data.qpos[0:3].copy()
                a, b = p - np.r_[arrow["dv"], 0] * 0.8, p
                g = viewer.user_scn.geoms[0]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                    np.array([1, 0.1, 0.1, 1], dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, a, b)
                viewer.user_scn.ngeom = 1
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
