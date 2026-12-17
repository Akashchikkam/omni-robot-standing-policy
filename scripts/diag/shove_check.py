"""Shove test (§5.74): each robot stands 3 s, gets ONE shove (a sudden sideways speed of the pelvis, like being pushed),
then must stay up 4 s more. Speeds 0.3 / 0.5 / 0.7 / 1.0 m/s, from the front, back, left and right (relative to where
the robot faces) = 16 shoves per robot. Same absolute speeds for every robot (like published humanoid push tests).
    .venv/bin/python -u scripts/diag/shove_check.py runs/X [robots]
"""
import multiprocessing as mp
import sys

import numpy as np

ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "adam_lite", "h1_2", "h2")
SPEEDS = (0.3, 0.5, 0.7, 1.0)
DIRS = (("front", 180), ("back", 0), ("left", 270), ("right", 90))   # pushed FROM the front = moved backward, etc.


def shove(job):
    run, robot = job
    sys.path.insert(0, ".")
    from policy import load_policy
    from stand_env import AsimovStandEnv
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    e.set_stance({robot: e.ideal_stance()})
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("walk"):                                  # §5.77 walking policy: tested here with the 'stand' command
        e.set_walk(True, clock=bool(a.get("walk_clock")))
        e.set_command([0.0, 0.0, 0.0])
    if a.get("cmd_scale"):
        e.set_cmd_scale(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))
    ok = {s: 0 for s in SPEEDS}
    tilts = []                                     # worst sole tilt of a foot on the ground after each shove
    for s in SPEEDS:
        for _, deg in DIRS:
            obs = e.reset(seed=0)[0]
            d = e.data
            fell, worst = False, 0.0
            for t in range(350):
                if t == 150:
                    q = d.qpos[3:7]
                    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    ang = yaw + np.radians(deg)
                    d.qvel[0:2] += s * np.array([np.cos(ang), np.sin(ang)])
                obs, _, term, _, _ = e.step(act(obs))
                if t > 150:
                    c = e._foot_contacts()
                    for b, n, on in zip(e.foot_bodies, e._sole_n, c):
                        if on:
                            worst = max(worst, np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1, 1))))
                if term:
                    fell = True
                    break
            ok[s] += not fell
            tilts.append(worst)
    tot = sum(ok.values())
    return (f"{robot:9s} shoves survived {tot:2d}/{4 * len(SPEEDS)} | " + "  ".join(f"{s} m/s {ok[s]}/4" for s in SPEEDS)
            + f" | foot tilt on the ground after a shove: median {np.median(tilts):4.1f} deg")


if __name__ == "__main__":
    run = sys.argv[1]
    pos = [x for x in sys.argv[2:] if not x.startswith("--")]
    robots = pos[0].split(",") if pos else ROBOTS
    with mp.get_context("spawn").Pool(6) as pool:
        for line in pool.imap(shove, [(run, r) for r in robots]):
            print(line, flush=True)
