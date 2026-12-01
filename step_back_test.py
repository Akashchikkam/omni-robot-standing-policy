"""Can a policy put its feet back after ending up in a bad stance? (no pushes)

    .venv/bin/python step_back_test.py runs/switch_v6_db3i runs/stand_student_v6_backup --episodes 10

Each episode starts in a 'post-shove' stance: feet planted wide and flat (up to 0.4 rad extra hip roll),
legs/waist twisted, one foot ahead (stand_env bad start). Measured per robot (mean over episodes):
  foot error   how far the feet are from their proper place (cm: width + stagger + 10 cm per rad of foot yaw)
               at the start and after 1, 3, 6 and 10 s
  steps        foot lift-offs in the 10 s;  twist  hip/waist twist at 10 s (deg);  falls
"""
import argparse

import numpy as np

import scene
from policy import load_policy
from stand_env import AsimovStandEnv

TIMES = [1, 3, 6, 10]
YAW_J = [scene.POLICY_JOINTS.index(j) for j in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint")]


def measure(run, robot, episodes, wide):
    act, _, cfg = load_policy(run)
    env = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.05, action_limit=cfg.get("action_limit", 1.0),
                         history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
                         feel=cfg.get("feel", False), priv=cfg.get("priv", False), joint_limits=cfg.get("joint_limits"))
    env.set_bad_start(1.0, wide, True)
    dt = env.model.opt.timestep * 4
    rows, falls = [], 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=3000 + ep)
        err = [env._stance_err()]
        lifts, prev, fell = 0, env._foot_contacts().copy(), False
        for t in range(1, int(TIMES[-1] / dt) + 1):
            obs, _, term, _, _ = env.step(act(obs))
            if term:
                fell = True
                break
            c = env._foot_contacts()
            lifts += int(np.sum(prev & ~c))
            prev = c.copy()
            if any(abs(t * dt - s) < dt / 2 for s in TIMES):
                err.append(env._stance_err())
        if fell:
            falls += 1
            continue
        d = env.data
        twist = np.degrees(np.mean(np.abs((env.valid * (d.qpos[env.pol_qadr] - env.q_default[env.pol_qadr]))[YAW_J])))
        rows.append(err + [lifts, twist])
    out = np.mean(rows, 0) if rows else np.full(len(TIMES) + 3, np.nan)
    return out, falls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--robots", nargs="+", default=["asimov", "g1", "h1"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--wide", type=float, default=0.4, help="max extra hip roll of the start stance (rad)")
    args = ap.parse_args()
    print(f"Step-back test: start wide/twisted (hip roll up to {args.wide} rad, feet flat), no pushes, "
          f"{args.episodes} episodes. Foot error in cm.\n")
    print(f"{'run':24}{'robot':8}{'start':>7}" + "".join(f"{str(s) + ' s':>7}" for s in TIMES)
          + f"{'steps':>7}{'twist°':>8}{'falls':>7}")
    for run in args.runs:
        for robot in args.robots:
            out, falls = measure(run, robot, args.episodes, args.wide)
            name = run.rstrip("/").split("/")[-1].replace("_backup", "")
            print(f"{name:24}{robot:8}" + "".join(f"{100 * x:7.1f}" for x in out[:len(TIMES) + 1])
                  + f"{out[-2]:7.1f}{out[-1]:8.1f}{falls:7d}")


if __name__ == "__main__":
    main()
