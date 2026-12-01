"""Watch the policy in the MuJoCo viewer. On macOS run with mjpython:

    .venv/bin/mjpython play.py runs/stand_v1          # trained policy
    .venv/bin/mjpython play.py --pd-only               # no policy, PD only (falls)

Push the robot yourself: double-click a body part to select it, then hold
Ctrl and right-drag to apply a force. Random pushes also happen every few seconds.
The episode resets itself when the robot falls or after 20 s.
"""
import argparse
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
    ap.add_argument("--gravity", type=float, default=1.0, help="gravity as a multiple of Earth's (e.g. 0.5, 1.5)")
    args = ap.parse_args()

    limit, robot, obs_kw = 1.0, args.robot or "asimov", {}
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
    env = AsimovStandEnv(push_prob=0.0 if args.no_pushes else 0.005,
                         push_speed=args.push_speed, init_noise=0.0, action_limit=limit, robot=robot,
                         **obs_kw)
    env.model.opt.gravity[2] = -9.81 * args.gravity
    if args.no_limit:
        env.max_steps = 10 ** 12
    if args.slope:
        import numpy as np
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
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -15, 135
        while viewer.is_running():
            t0 = time.time()
            obs, _, term, trunc, info = env.step(act(obs))
            if term or trunc:
                print(f"fell after {env.steps * dt:.1f} s" if info["fell"] else "20 s episode done", "- resetting")
                obs = reset()
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
