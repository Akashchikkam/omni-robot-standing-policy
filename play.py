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

    obs, _ = env.reset(seed=0)
    dt = env.model.opt.timestep * 4
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -15, 135
        while viewer.is_running():
            t0 = time.time()
            obs, _, term, trunc, info = env.step(act(obs))
            if term or trunc:
                print("fell" if info["fell"] else "20 s episode done", "- resetting")
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
